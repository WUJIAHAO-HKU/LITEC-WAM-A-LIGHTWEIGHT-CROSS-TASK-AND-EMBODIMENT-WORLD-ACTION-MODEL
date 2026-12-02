"""Temporally consistent, action-label-preserving camera augmentations. No synthetic actions."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import build_backbone


def draw_spec(rng):
    return {'angle':float(rng.uniform(-6,6)), 'scale':float(rng.uniform(.94,1.06)),
            'dx':float(rng.uniform(-4,4)), 'dy':float(rng.uniform(-4,4)),
            'brightness':float(rng.uniform(.78,1.22)), 'contrast':float(rng.uniform(.85,1.15)),
            'gamma':float(rng.uniform(.85,1.15)),
            'color':rng.uniform(.92,1.08,3).tolist(),
            'blur':float(rng.choice([0.,0.,.4,.7]))}


def transform(rgb,spec):
    if rgb.shape!=(64,64,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected model-resolution uint8 RGB')
    affine=cv2.getRotationMatrix2D((31.5,31.5),spec['angle'],spec['scale'])
    affine[:,2]+=np.array([spec['dx'],spec['dy']])
    image=cv2.warpAffine(rgb,affine,(64,64),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    x=image.astype(np.float32)/255.
    x=(x-.5)*spec['contrast']+.5
    x=np.power(np.clip(x,0,1),spec['gamma'])*spec['brightness']*np.array(spec['color'])[None,None]
    image=np.round(np.clip(x,0,1)*255).astype(np.uint8)
    if spec['blur']>0: image=cv2.GaussianBlur(image,(3,3),spec['blur'])
    return image


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','base','data-root','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--train-variants',type=int,default=32)
    p.add_argument('--val-variants',type=int,default=6)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    data=torch.load(args.cache,map_location='cpu',weights_only=False)
    model=build_backbone(torch.load(args.base,map_location='cpu',weights_only=False)).cuda().eval()
    specs={}
    for split,count,seed in [('train',args.train_variants,814),('validation',args.val_variants,1931)]:
        rng=np.random.default_rng(seed)
        specs[split]=[[draw_spec(rng),draw_spec(rng)] for _ in range(count)]
    output=[]
    for ep,info in zip(data['episodes'],data['manifest']['episodes']):
        folder=args.data_root/ep['recording']
        rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
        raw=[]
        for role in info['views']:
            images=[]
            for row in rows:
                bgr=cv2.imdecode(np.fromfile(folder/row['images'][role],dtype=np.uint8),cv2.IMREAD_COLOR)
                if bgr is None:raise ValueError('Unreadable source image')
                images.append(cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
            raw.append(images)
        entry={'recording':ep['recording']}
        for split,variants in specs.items():
            encoded=[]
            for variant_id,pair_spec in enumerate(variants):
                views=[]
                for view in range(2):
                    images=np.stack([transform(rgb,pair_spec[view]) for rgb in raw[view]])
                    tensors=torch.from_numpy(images).permute(0,3,1,2)
                    features=torch.cat([model.visual(x.cuda().float()/127.5-1).cpu().half() for x in tensors.split(128)])
                    views.append(features)
                encoded.append(torch.stack(views,1))
                print('AUGMENT '+json.dumps({'recording':ep['recording'],'split':split,'variant':variant_id}),flush=True)
            entry[split]=torch.stack(encoded)
        output.append(entry)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'schema':'litec-wam.camera-augmentation.v1','episodes':output,'specs':specs,
                'source_cache':str(args.cache),'generated_action_labels':False,
                'scope':'Camera nuisance transforms, not new physical trajectories. Same transform for all times per view.'},args.output)
    print('AUGMENT_CACHE_COMPLETE',flush=True)


if __name__=='__main__':main()
