"""Cache temporally consistent small camera-plane translations of real demos.

No mirroring, object relocation, action synthesis or real trial success labels.
The identical transform is applied to every past/future frame of a variant.
These augmentations cannot replace demonstrations of changed object poses.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch

# Offsets are measured AFTER resizing to the model's 64x64 RGB input.
VARIANTS = [
    ('train_left',(-2,0),(1,0)), ('train_right',(2,0),(-1,0)),
    ('train_up',(0,-2),(0,1)), ('train_down',(0,2),(0,-1)),
    ('dev_diagonal_a',(1,1),(-1,1)), ('dev_diagonal_b',(-1,-1),(1,-1))]


def shift_image(rgb, offset):
    if rgb.shape != (64,64,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected 64x64 uint8 RGB')
    dx,dy=offset
    if not isinstance(dx,int) or not isinstance(dy,int) or max(abs(dx),abs(dy))>2:
        raise ValueError('Only predefined small integer camera shifts allowed')
    return cv2.warpAffine(rgb,np.float32([[1,0,dx],[0,1,dy]]),(64,64),
                          flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)


def main():
    from train_multitask import load_policy
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','appearance','checkpoint','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.3)
    model,_=load_policy(args.checkpoint);model.eval()
    base=torch.load(args.cache,map_location='cpu',weights_only=False)
    previous=torch.load(args.appearance,map_location='cpu',weights_only=False)
    if previous['schema']!='tape_appearance_spatial_v1' or previous['source_cache']!=str(args.cache):
        raise ValueError('Wrong appearance parent')
    expected=[e['recording'] for e in base['episodes']]
    if expected != [e['recording'] for e in previous['episodes']]:
        raise ValueError('Augmentation episode order mismatch')
    new_episodes=[]
    with torch.inference_mode():
        for ep,spec,old in zip(base['episodes'],base['manifest']['episodes'],previous['episodes'],strict=True):
            root=args.data_root/ep['recording']
            rows=[json.loads(s) for s in (root/'trajectory.jsonl').read_text().splitlines()]
            meta=json.loads((root/'metadata.json').read_text())
            if spec['physical_views']!=['global','wrist'] or [meta['camera_mapping'][v] for v in spec['views']]!=spec['expected_indices']:
                raise ValueError('Camera roles not verified')
            outputs=[]
            for view,role in enumerate(spec['views']):
                images=[]
                for row in rows:
                    frame=cv2.imread(str(root/row['images'][role]))
                    if frame is None:raise ValueError('Missing real RGB')
                    images.append(cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
                variants=[]
                for variant in VARIANTS:
                    grids=[]
                    for start in range(0,len(images),32):
                        transformed=np.stack([shift_image(im,variant[view+1]) for im in images[start:start+32]])
                        x=torch.from_numpy(transformed).cuda().permute(0,3,1,2).float()/127.5-1
                        grids.append(model.backbone.visual.net(x).cpu())
                    grid=torch.cat(grids);pooled=grid.mean((-2,-1))
                    variants.append((pooled,(grid-pooled[...,None,None]).half()))
                    print(json.dumps({'episode':ep['recording'],'physical_view':spec['physical_views'][view],
                                      'variant':variant[0]}),flush=True)
                outputs.append(variants)
            visual=torch.stack([torch.stack([outputs[v][k][0] for v in range(2)],1) for k in range(6)])
            spatial=torch.stack([torch.stack([outputs[v][k][1] for v in range(2)],1) for k in range(6)])
            new_episodes.append({'recording':ep['recording'],
                'visual':torch.cat([old['visual'],visual]),'spatial':torch.cat([old['spatial'],spatial])})
    n=len(previous['transforms'])
    output=dict(previous)
    output.update(transforms=previous['transforms']+[{'name':v[0],'global_shift':v[1],'wrist_shift':v[2]} for v in VARIANTS],
                  episodes=new_episodes, train_variants=previous['train_variants']+list(range(n,n+4)),
                  dev_variants=previous['dev_variants']+[n+4,n+5],
                  source_appearance_cache=str(args.appearance),action_labels_generated=False,
                  augmentation_scope='Small virtual camera translations, identical across history and future; no object-pose labels invented',
                  robot_commands_sent=False)
    temporary=args.output.with_suffix('.tmp')
    torch.save(output,temporary);temporary.replace(args.output)
    print('CACHE COMPLETE '+str(args.output),flush=True)


if __name__=='__main__':main()
