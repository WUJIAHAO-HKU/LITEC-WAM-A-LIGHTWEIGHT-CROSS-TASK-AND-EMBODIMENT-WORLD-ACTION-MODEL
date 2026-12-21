"""Equal-magnitude, one-camera-at-a-time shift diagnostic; no hardware access."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from tape_visual_variations import transform,view
from audit_tape_visual_branches import evaluate_actions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    t=args.root/'training';b=t/'tape_four_episodes_225720_v1'
    data=SpatialData(b/'real_cache.pt',b/'spatial.pt')
    model,_=load_policy(t/'tape_precision_repair_20260920_v1/candidate_full_precision_step1000.pt');model.eval()
    specs=[(0,-2),(0,2),(1,-2),(1,2)];aug=[]
    with torch.inference_mode():
        for i,(ep,spec) in enumerate(zip(data.episodes,data.payload['manifest']['episodes'],strict=True)):
            folder=args.root/'data'/ep['recording']
            rows=[json.loads(s) for s in (folder/'trajectory.jsonl').read_text().splitlines() if s.strip()]
            meta=json.loads((folder/'metadata.json').read_text())
            if spec['physical_views']!=['global','wrist'] or [meta['camera_mapping'][v] for v in spec['views']]!=spec['expected_indices']:
                raise ValueError('Unverified camera roles')
            if len(rows)!=len(ep['state']):raise ValueError('Frame mismatch')
            images={}
            for index,role in enumerate(spec['views']):
                images[index]=[]
                for row in rows:
                    im=cv2.imdecode(np.fromfile(folder/row['images'][role],np.uint8),cv2.IMREAD_COLOR)
                    if im is None:raise ValueError('Missing real image')
                    images[index].append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(64,64),interpolation=cv2.INTER_AREA))
            visual=[];spatial=[]
            for camera,dx in specs:
                grids=[]
                for k in range(0,len(rows),64):
                    rgb=np.stack([transform(im,view(dx=dx)) for im in images[camera][k:k+64]])
                    x=torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/127.5-1
                    grids.append(model.backbone.visual.net(x))
                grid=torch.cat(grids);mean=grid.mean((-2,-1))
                v=ep['visual'].clone();sp=data.maps[i].clone()
                v[:,camera]=mean;sp[:,camera]=(grid-mean[...,None,None]).half()
                visual.append(v);spatial.append(sp)
            aug.append(dict(visual=torch.stack(visual),spatial=torch.stack(spatial)))
    data.appearance={'episodes':aug}
    result={'shift_pixels_at_64x64':2,'scope':'Virtual image-plane translation only, not physical camera recalibration or task success','models':{}}
    for name,path in [('original',t/'tape_precision_repair_20260920_v1/candidate_full_precision_step1000.pt'),
                      ('previous_robust',t/'tape_visual_generalization_20260920_v1/fit/last.pt')]:
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
        values={f'{camera}_{dx}':evaluate_actions(model,data,k) for k,(camera,dx) in enumerate(specs)}
        result['models'][name]=values
        print(json.dumps({'model':name,'mae':{k:v['mae'] for k,v in values.items()}}),flush=True)
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
