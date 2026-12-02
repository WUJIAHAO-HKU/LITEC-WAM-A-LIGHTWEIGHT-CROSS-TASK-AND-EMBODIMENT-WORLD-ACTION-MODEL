"""Cache observed context only for labelled-as-such domain-feasibility calibration.

No target actions, no future images, no generated trajectories, no robot I/O.
The supplied scenes become calibration data and cannot be called held-out tests.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy
from so101_wam import normalize
from infer_tape_wam import validate_history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--scene',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,_=load_policy(args.checkpoint);model.eval()
    features=[];maps=[];states=[];provenance=[]
    with torch.no_grad():
        for scene in args.scene:
            f=scene/'input_samples.jsonl'
            if not f.exists():f=scene/'shadow.jsonl'
            for row in [json.loads(x) for x in f.read_text().splitlines() if x.strip()]:
                if row['motor_writes_sent'] is not False:raise ValueError('Not a read-only scene record')
                ids=row.get('frames',list(range(row['sample']*5,row['sample']*5+5)))
                streams=[]
                for role in ('global','wrist'):
                    frames=[]
                    for k in ids:
                        bgr=cv2.imread(str(scene/role/f'{k:06d}.png'))
                        if bgr is None:raise ValueError('Missing scene RGB')
                        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                    streams.append(frames)
                q=np.asarray([o['native_state'] for o in row['observations']],dtype=np.float32)
                validate_history(*streams,q)
                # Old records have 125-141 ms host cadence. They are STATIC-start
                # constraints only, never temporal rollout/velocity supervision.
                if np.abs(q-q[-1]).max()>1.:raise ValueError('Historical cadence mismatch: moving scene cannot be used')
                v=[];sp=[]
                for stream in streams:
                    rgb=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in stream])
                    x=torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/127.5-1
                    grid=model.backbone.visual.net(x);mean=grid.mean((-2,-1))
                    v.append(mean.cpu());sp.append((grid-mean[...,None,None]).half().cpu())
                features.append(torch.stack(v,1));maps.append(torch.stack(sp,1))
                states.append(normalize(torch.from_numpy(q)))
                provenance.append({'scene':str(scene),'sample':row['sample'],'frames':ids,
                    'state_history_max_change_native':float(np.abs(q-q[-1]).max()),
                    'purpose':'static-observation joint-domain constraint only; not a task-action label'})
    torch.save({'schema':'tape_unlabelled_feasibility_v1','visual':torch.stack(features),
        'spatial':torch.stack(maps),'state':torch.stack(states),'provenance':provenance,
        'source_checkpoint':str(args.checkpoint),'task_id':1,'has_action_labels':False,
        'scenes_are_held_out':False,'real_world_success':'NOT EVALUATED','robot_commands_sent':False},args.output)
    print(json.dumps({'observations':len(states),'output':str(args.output),'has_action_labels':False}),flush=True)


if __name__=='__main__':main()
