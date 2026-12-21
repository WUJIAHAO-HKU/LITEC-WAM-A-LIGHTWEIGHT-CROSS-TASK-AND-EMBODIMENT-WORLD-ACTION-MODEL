"""Lossless XOR checkpoint transport against an existing exact parent; no quantization."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import torch


def digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['pack','unpack'])
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    base=torch.load(args.base,map_location='cpu',weights_only=False)
    if args.mode=='pack':
        saved=torch.load(args.source,map_location='cpu',weights_only=False)
        meta=dict(base_sha256=hashlib.sha256(args.base.read_bytes()).hexdigest(),base_model_digest=digest(base['model']),
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  model_digest=digest(saved['model']),tensors=[])
        with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            buf=io.BytesIO();torch.save({k:v for k,v in saved.items() if k!='model'},buf)
            z.writestr('payload.pt',buf.getvalue())
            for i,(key,value) in enumerate(saved['model'].items()):
                arr=value.cpu().contiguous().numpy()
                item=dict(key=key,shape=list(arr.shape),dtype=arr.dtype.str,file=f'{i}.bin')
                raw=np.frombuffer(arr.tobytes(),dtype=np.uint8)
                if key in base['model']:
                    old=base['model'][key].cpu().contiguous().numpy()
                    if old.shape!=arr.shape or old.dtype!=arr.dtype:raise ValueError(key)
                    raw=np.bitwise_xor(raw,np.frombuffer(old.tobytes(),dtype=np.uint8))
                    item['xor']=True
                else:item['xor']=False
                if raw.any():z.writestr(item['file'],raw.tobytes())
                else:item['file']=None
                meta['tensors'].append(item)
            z.writestr('manifest.json',json.dumps(meta))
    else:
        with zipfile.ZipFile(args.source) as z:
            meta=json.loads(z.read('manifest.json'))
            assert (hashlib.sha256(args.base.read_bytes()).hexdigest()==meta['base_sha256'] or
                    digest(base['model'])==meta.get('base_model_digest'))
            saved=torch.load(io.BytesIO(z.read('payload.pt')),map_location='cpu',weights_only=False)
            state={}
            for item in meta['tensors']:
                count=int(np.prod(item['shape']))*np.dtype(item['dtype']).itemsize
                raw=np.frombuffer(z.read(item['file']),np.uint8) if item['file'] else np.zeros(count,np.uint8)
                if item['xor']:
                    old=base['model'][item['key']].cpu().contiguous().numpy()
                    raw=np.bitwise_xor(raw,np.frombuffer(old.tobytes(),np.uint8))
                state[item['key']]=torch.from_numpy(np.frombuffer(raw.tobytes(),np.dtype(item['dtype'])).reshape(item['shape']).copy())
            assert digest(state)==meta['model_digest']
            saved['model']=state
            saved['transport_source_checkpoint_sha256']=meta['source_sha256']
            saved['transport_model_digest_verified']=meta['model_digest']
            torch.save(saved,args.output)
    print(args.output,args.output.stat().st_size,flush=True)


if __name__=='__main__':main()
