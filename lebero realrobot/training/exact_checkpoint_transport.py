"""Lossless XOR transport against a verified local checkpoint; NEVER quantizes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import torch


def digest(state):
    h=hashlib.sha256()
    for key,t in sorted(state.items()):
        x=t.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def encode(base, target):
    parts={}
    for name,t in target['model'].items():
        t=t.detach().cpu().contiguous();old=base['model'].get(name)
        if old is not None and old.shape==t.shape and old.dtype==t.dtype:
            delta=t.reshape(-1).view(torch.uint8)^old.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            parts[name]=dict(mode='xor',delta=delta,shape=tuple(t.shape),dtype=t.dtype)
        else:parts[name]=dict(mode='literal',value=t)
    return dict(schema='lossless_checkpoint_xor_v1',base_digest=digest(base['model']),
                target_digest=digest(target['model']),metadata={k:v for k,v in target.items() if k!='model'},parts=parts)


def decode(base, payload):
    if payload.get('schema')!='lossless_checkpoint_xor_v1' or digest(base['model'])!=payload['base_digest']:
        raise ValueError('Wrong base or invalid transport schema')
    state={}
    for name,r in payload['parts'].items():
        if r['mode']=='literal':state[name]=r['value']
        elif r['mode']=='xor':
            raw=base['model'][name].detach().cpu().contiguous().reshape(-1).view(torch.uint8)^r['delta']
            state[name]=raw.view(r['dtype']).reshape(r['shape'])
        else:raise ValueError('Unknown transport mode')
    if digest(state)!=payload['target_digest']:raise ValueError('Tensor integrity check failed')
    return {**payload['metadata'],'model':state}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('encode','decode'))
    for key in ('base','input','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    if a.output.exists():raise FileExistsError(a.output)
    base=torch.load(a.base,map_location='cpu',weights_only=False)
    if a.mode=='encode':
        target=torch.load(a.input,map_location='cpu',weights_only=False);payload=encode(base,target)
        with a.output.open('xb') as stream:
            with gzip.GzipFile(fileobj=stream,mode='wb',compresslevel=3) as zipped:torch.save(payload,zipped)
        print(json.dumps(dict(bytes=a.output.stat().st_size,base_digest=payload['base_digest'],target_digest=payload['target_digest'])))
    else:
        with gzip.open(a.input,'rb') as f:payload=torch.load(f,map_location='cpu',weights_only=False)
        result=decode(base,payload)
        with a.output.open('xb') as f:torch.save(result,f)
        reread=torch.load(a.output,map_location='cpu',weights_only=False)
        if digest(reread['model'])!=payload['target_digest']:raise RuntimeError('Saved checkpoint failed verification')
        print(json.dumps(dict(model_digest=payload['target_digest'],step=reread['step'],execution_authorized=reread['execution_authorized'],bytes=a.output.stat().st_size)))


if __name__=='__main__':main()
