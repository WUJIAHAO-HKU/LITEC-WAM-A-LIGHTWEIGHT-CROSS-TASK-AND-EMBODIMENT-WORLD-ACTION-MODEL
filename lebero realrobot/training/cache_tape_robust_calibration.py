"""Photometric variants of real stationary contexts; NO action/future labels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy
from so101_wam import normalize
from infer_tape_wam import validate_history

# Modest sensor appearance changes. No geometric warp or object relocation.
VARIANTS=[('original',1.,1.,(1.,1.,1.)),
          ('dark',.94,1.,(1.,1.,1.)),('bright',1.06,1.,(1.,1.,1.)),
          ('gamma_low',1.,.95,(1.,1.,1.)),('gamma_high',1.,1.05,(1.,1.,1.)),
          ('warm',1.,1.,(1.03,1.,.97)),('cool',1.,1.,(.97,1.,1.03))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','scene','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--independent-views',action='store_true',help='Also vary each camera independently, without image geometry changes')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    binding=json.loads((args.scene/'camera_binding.json').read_text())
    if binding['wrist']['physical_role']!='right_follower_wrist':raise ValueError('Unverified wrist')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,_=load_policy(args.checkpoint);model.eval()
    rows=[json.loads(x) for x in (args.scene/'input_samples.jsonl').read_text().splitlines() if x.strip()][:4]
    features=[];maps=[];states=[];provenance=[]
    variants=[(*v,'both') for v in VARIANTS]
    if args.independent_views:
        variants += [(name+'_'+role,gain,gamma,gains,role)
                     for name,gain,gamma,gains in VARIANTS[1:]
                     for role in ('global','wrist')]
    with torch.inference_mode():
        for row in rows:
            if row['motor_writes_sent'] is not False:raise ValueError('Expected read-only observations')
            streams=[]
            for role in ('global','wrist'):
                images=[]
                for frame in row['frames']:
                    im=cv2.imdecode(np.fromfile(args.scene/role/f'{frame:06d}.png',np.uint8),cv2.IMREAD_COLOR)
                    if im is None:raise ValueError('Missing source frame')
                    images.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                streams.append(images)
            q=np.array([o['native_state'] for o in row['observations']],np.float32)
            validate_history(*streams,q)
            if np.abs(q-q[-1]).max()>1:raise ValueError('Not a static calibration scene')
            for name,gain,gamma,rgb_gain,apply_view in variants:
                vs=[];ss=[]
                for role,stream in zip(('global','wrist'),streams):
                    rgb=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in stream])
                    x=torch.tensor(rgb,device='cuda').permute(0,3,1,2).float()/255
                    if apply_view in ('both',role):
                        x=(x.pow(gamma)*gain*x.new_tensor(rgb_gain)[None,:,None,None]).clamp(0,1)
                    x=x.mul(255).round()/127.5-1
                    grid=model.backbone.visual.net(x);mean=grid.mean((-2,-1))
                    vs.append(mean.cpu());ss.append((grid-mean[...,None,None]).half().cpu())
                features.append(torch.stack(vs,1));maps.append(torch.stack(ss,1));states.append(normalize(torch.tensor(q)))
                provenance.append({'scene':str(args.scene),'sample':row['sample'],'variant':name,'apply_view':apply_view,
                    'purpose':'unlabelled physical-domain constraint only; no action or success label'})
    torch.save({'schema':'tape_unlabelled_feasibility_v1','visual':torch.stack(features),
        'spatial':torch.stack(maps),'state':torch.stack(states),'task_id':1,'provenance':provenance,
        'has_action_labels':False,'source_checkpoint':str(args.checkpoint),
        'scenes_are_held_out':False,'robot_commands_sent':False,'variants':variants},args.output)
    print(json.dumps({'contexts':len(states),'real_sources':len(rows),'action_labels':False}))


if __name__=='__main__':main()
