"""Frozen spatial/pooled features under temporal-consistent appearance changes.

No image geometry changes, invented actions, live-scene labels, or robot I/O.
Future targets use the SAME appearance transform as their observation history.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy

TRANSFORMS = [
    ('train_dark', .85, 1., 1.), ('train_bright', 1.15, 1., 1.),
    ('train_gamma_low', 1., 1., .8), ('train_gamma_high', 1., 1., 1.2),
    ('dev_dark_contrast', .93, 1.05, 1.), ('dev_bright_contrast', 1.07, .95, 1.)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','checkpoint','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.3)
    model,_=load_policy(a.checkpoint); model.eval()
    source=torch.load(a.cache,map_location='cpu',weights_only=False)
    episodes=[]
    with torch.no_grad():
        for ep,spec in zip(source['episodes'],source['manifest']['episodes']):
            folder=a.data_root/ep['recording']
            rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
            meta=json.loads((folder/'metadata.json').read_text())
            if spec['physical_views']!=['global','wrist'] or [meta['camera_mapping'][v] for v in spec['views']]!=spec['expected_indices']:
                raise ValueError('Unverified camera mapping')
            view_outputs=[]
            for role in spec['views']:
                images=[]
                for row in rows:
                    im=cv2.imread(str(folder/row['images'][role]))
                    if im is None: raise ValueError('Missing RGB')
                    images.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
                rgb=torch.from_numpy(np.stack(images)).permute(0,3,1,2)
                variants=[]
                for name,brightness,contrast,gamma in TRANSFORMS:
                    grids=[]
                    for chunk in rgb.split(64):
                        x=chunk.cuda().float()/255
                        x=((x.pow(gamma)-.5)*contrast+.5)*brightness
                        # Explicit 8-bit camera-like quantization, identical for all frames.
                        x=x.clamp(0,1).mul(255).round()/127.5-1
                        grids.append(model.backbone.visual.net(x).cpu())
                    grid=torch.cat(grids);mean=grid.mean((-2,-1))
                    variants.append((mean,(grid-mean[...,None,None]).half()))
                    print(json.dumps({'episode':ep['recording'],'view':role,'transform':name}),flush=True)
                view_outputs.append(variants)
            episodes.append({'recording':ep['recording'],
                'visual':torch.stack([torch.stack([view_outputs[v][k][0] for v in range(2)],1) for k in range(len(TRANSFORMS))]),
                'spatial':torch.stack([torch.stack([view_outputs[v][k][1] for v in range(2)],1) for k in range(len(TRANSFORMS))])})
    tmp=a.output.with_suffix('.tmp')
    torch.save({'schema':'tape_appearance_spatial_v1','source_cache':str(a.cache),
        'transforms':TRANSFORMS,'train_variants':[0,1,2,3],'dev_variants':[4,5],
        'episodes':episodes,'action_labels_generated':False,'robot_commands_sent':False},tmp)
    tmp.replace(a.output)


if __name__=='__main__': main()
