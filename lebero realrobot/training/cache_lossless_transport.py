"""Lossless temporal-XOR transport for an offline RGB cache."""
import argparse
import io
import json
import hashlib
import zipfile
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['pack','unpack'])
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.mode=='pack':
        data=torch.load(a.source,map_location='cpu',weights_only=False)
        manifest=[]
        with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for i,ep in enumerate(data['episodes']):
                arr=ep.pop('pixels').contiguous().numpy();delta=arr.copy()
                delta[1:]=np.bitwise_xor(arr[1:],arr[:-1])
                manifest.append({'shape':list(arr.shape),'sha256':hashlib.sha256(arr.tobytes()).hexdigest()})
                z.writestr(f'pixels_{i}.bin',delta.tobytes())
            buf=io.BytesIO();torch.save(data,buf);z.writestr('data.pt',buf.getvalue())
            z.writestr('manifest.json',json.dumps(manifest))
    else:
        with zipfile.ZipFile(a.source) as z:
            data=torch.load(io.BytesIO(z.read('data.pt')),map_location='cpu',weights_only=False)
            for i,m in enumerate(json.loads(z.read('manifest.json'))):
                delta=np.frombuffer(z.read(f'pixels_{i}.bin'),np.uint8).reshape(m['shape'])
                arr=np.bitwise_xor.accumulate(delta,axis=0)
                assert hashlib.sha256(arr.tobytes()).hexdigest()==m['sha256']
                data['episodes'][i]['pixels']=torch.from_numpy(arr.copy())
        torch.save(data,a.output)
    print(a.output,a.output.stat().st_size,flush=True)


if __name__=='__main__':main()
