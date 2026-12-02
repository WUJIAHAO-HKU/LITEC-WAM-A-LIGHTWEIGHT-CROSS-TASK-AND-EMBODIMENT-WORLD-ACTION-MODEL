"""Frozen features of independent-camera augmentations of four real demos."""
import argparse
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from tape_visual_variations import VARIANTS, transform
from train_multitask import load_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','checkpoint','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if shutil.disk_usage(a.output.parent).free<8*1024**3:raise RuntimeError('Low disk')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,_=load_policy(a.checkpoint);model.eval()
    source=torch.load(a.cache,map_location='cpu',weights_only=False)
    episodes=[]
    with torch.inference_mode():
        for ep,spec in zip(source['episodes'],source['manifest']['episodes'],strict=True):
            folder=a.data_root/ep['recording']
            rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
            meta=json.loads((folder/'metadata.json').read_text())
            if spec['physical_views']!=['global','wrist'] or [meta['camera_mapping'][v] for v in spec['views']]!=spec['expected_indices']:
                raise ValueError('Unverified camera mapping')
            if len(rows)!=len(ep['state']):raise ValueError('Frame count mismatch')
            outputs=[]
            for role,physical in zip(spec['views'],('global_view','wrist_view'),strict=True):
                images=[]
                for row in rows:
                    im=cv2.imdecode(np.fromfile(folder/row['images'][role],np.uint8),cv2.IMREAD_COLOR)
                    if im is None:raise ValueError('Missing RGB')
                    images.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
                view_outputs=[]
                for variant in VARIANTS:
                    grids=[]
                    for start in range(0,len(images),64):
                        rgb=np.stack([transform(im,variant[physical]) for im in images[start:start+64]])
                        x=torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/127.5-1
                        grids.append(model.backbone.visual.net(x).cpu())
                    grid=torch.cat(grids);pooled=grid.mean((-2,-1))
                    view_outputs.append((pooled,(grid-pooled[...,None,None]).half()))
                outputs.append(view_outputs)
                print('ENCODED',ep['recording'],physical,len(VARIANTS),flush=True)
            episodes.append(dict(recording=ep['recording'],
                visual=torch.stack([torch.stack([outputs[v][k][0] for v in range(2)],1) for k in range(len(VARIANTS))]),
                spatial=torch.stack([torch.stack([outputs[v][k][1] for v in range(2)],1) for k in range(len(VARIANTS))])))
    result=dict(schema='tape_appearance_spatial_v1',source_cache=str(a.cache),
        source_checkpoint=str(a.checkpoint),transforms=VARIANTS,
        train_variants=[i for i,v in enumerate(VARIANTS) if v['split']=='train'],
        dev_variants=[i for i,v in enumerate(VARIANTS) if v['split']=='dev'],episodes=episodes,
        action_labels_generated=False,robot_commands_sent=False,
        scope='Camera-only changes, same transform for history/future; real recorded action/state unchanged')
    temp=a.output.with_suffix('.tmp');torch.save(result,temp);temp.replace(a.output)
    print('COMPLETE',len(VARIANTS),a.output,flush=True)


if __name__=='__main__':main()
