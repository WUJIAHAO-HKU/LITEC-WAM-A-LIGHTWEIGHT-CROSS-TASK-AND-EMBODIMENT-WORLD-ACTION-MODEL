"""Cache frozen feature maps from the original RGB, preserving physical view mapping."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('checkpoint','cache','data-root','output'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,_=load_policy(args.checkpoint);model.eval()
    source=torch.load(args.cache,map_location='cpu',weights_only=False)
    entries=[]
    with torch.no_grad():
        for ep,spec in zip(source['episodes'],source['manifest']['episodes']):
            folder=args.data_root/ep['recording']
            rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
            meta=json.loads((folder/'metadata.json').read_text())
            if spec['physical_views']!=['global','wrist'] or [meta['camera_mapping'][v] for v in spec['views']]!=spec['expected_indices']:
                raise ValueError('Camera mapping mismatch')
            streams=[]
            for view,role in enumerate(spec['views']):
                frames=[]
                for row in rows:
                    raw=cv2.imread(str(folder/row['images'][role]))
                    if raw is None:raise ValueError('Missing image')
                    frames.append(cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
                rgb=torch.from_numpy(np.stack(frames)).permute(0,3,1,2)
                maps=torch.cat([model.backbone.visual.net(x.cuda().float()/127.5-1).cpu() for x in rgb.split(64)])
                discrepancy=float((maps.mean((-2,-1))-ep['visual'][:,view]).abs().max())
                # Legacy feature cache used TF32; keep its original mean exactly.
                # Center maps so the residual adapter sees spatial deviations only.
                centered=maps-maps.mean((-2,-1),keepdim=True)
                streams.append(centered.half())
                print(json.dumps({'recording':ep['recording'],'view':role,'legacy_mean_max_difference':discrepancy}),flush=True)
            entries.append({'recording':ep['recording'],'spatial':torch.stack(streams,1)})
    torch.save({'schema':'tape_spatial_centered_v1','source_cache':str(args.cache),
        'source_checkpoint':str(args.checkpoint),'episodes':entries,
        'centering':'subtract per-channel spatial mean before float16 storage',
        'action_labels_generated':False},args.output)
    print('SPATIAL_CACHE_COMPLETE',flush=True)


if __name__=='__main__':main()
