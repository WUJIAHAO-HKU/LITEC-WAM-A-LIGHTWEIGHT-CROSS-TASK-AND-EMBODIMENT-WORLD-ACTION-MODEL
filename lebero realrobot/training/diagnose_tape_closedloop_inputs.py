"""Offline counterfactual input isolation using saved real frames; no robot I/O.

Mixed image/state inputs are DIAGNOSTICS ONLY, not demonstrations or labels.
"""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).with_name('local_runtime')))
from infer_tape_wam import TapeInPolicy


def rgb(path):
    frame=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if frame is None: raise ValueError('Unreadable observed image: '+str(path))
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--trial',type=Path)
    source.add_argument('--scene',type=Path,help='Saved read-only scene; inspect first and last samples')
    p.add_argument('--recordings',type=Path,default=Path('recordings'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(6);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    policy=TapeInPolicy(args.checkpoint,'cpu');policy.warmup()
    live_inputs=[]
    if args.trial:
        rows=[json.loads(s) for s in (args.trial/'control.jsonl').read_text().splitlines()]
        obs={r['frame']:r for r in rows if r['event']=='observation'}
        for frame in (9,15):
            ids=list(range(frame-4,frame+1))
            views=[[rgb(args.trial/role/f'{i:06d}.png') for i in ids] for role in ('global','wrist')]
            live_inputs.append(({'trial_frame':frame},views,[obs[i]['native_state'] for i in ids]))
    else:
        rows=[json.loads(s) for s in (args.scene/'input_samples.jsonl').read_text().splitlines()]
        if not rows:raise ValueError('Empty read-only scene')
        for index in sorted(set((0,len(rows)-1))):
            row=rows[index]
            ids=row['frames']
            if row['motor_writes_sent'] is not False or len(ids)!=5 or len(row['observations'])!=5:
                raise ValueError('Invalid read-only history')
            if any(not isinstance(i,int) or i<0 for i in ids) or any(b<=a for a,b in zip(ids,ids[1:])):
                raise ValueError('Invalid frame sequence')
            views=[[rgb(args.scene/role/f'{i:06d}.png') for i in ids] for role in ('global','wrist')]
            live_inputs.append(({'scene_sample':row['sample'],'scene_last_frame':ids[-1]},
                views,[o['native_state'] for o in row['observations']]))
    joints=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
    output=[]
    def evaluate(name,views,states,feedback=True,target=None):
        original=policy.model.forward
        try:
            if not feedback:
                policy.model.forward=lambda *a,**kw: original(*a,**kw,world_feedback=False)
            try:
                result=policy.predict(*views,states)
            except ValueError as exc:
                return {'condition':name,'world_feedback':feedback,'rejected':str(exc)}
        finally:policy.model.forward=original
        action=result['actions'][0]
        item={'condition':name,'world_feedback':feedback,'first_action':action.tolist(),
              'first_minus_current':(action-np.asarray(states[-1])).tolist(),
              'max_domain_correction':result['domain_correction_max_native']}
        if target is not None: item['first_minus_real_demo_goal']=(action-target).tolist()
        return item
    for demo,onset in [('trajectory_20260919_154233',26),('trajectory_20260919_165240',22),('trajectory_20260919_165406',26)]:
        root=args.recordings/demo
        dr=[json.loads(s) for s in (root/'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
        h=dr[onset-4:onset+1]
        dv=[[rgb(root/r['images'][role]) for r in h] for role in ('right_wrist','front')]
        ds=[[r['follower_actual'][side][j] for side in ('left','right') for j in joints] for r in h]
        # Actual state is sampled BEFORE this row's command is transmitted.
        # RealDataset.batch uses action[t:t+h]; first action target is row t,
        # whereas future state/visual targets start at t+1.
        target=np.array([dr[onset]['follower_goal'][side][j] for side in ('left','right') for j in joints])
        for source_info,lv,ls in live_inputs:
            result={'demo':demo,'demo_onset':onset,'demo_first_action_target_frame':onset,
                    **source_info,'conditions':[]}
            for name,views,states,feedback,tgt in [
                ('all_live',lv,ls,True,None),('all_live_world_off',lv,ls,False,None),
                ('all_demo',dv,ds,True,target),('demo_images_live_state',dv,ls,True,None),
                ('live_images_demo_state',lv,ds,True,None),
                ('live_global_demo_wrist_live_state',[lv[0],dv[1]],ls,True,None),
                ('demo_global_live_wrist_live_state',[dv[0],lv[1]],ls,True,None)]:
                result['conditions'].append(evaluate(name,views,states,feedback,tgt))
            output.append(result)
            print(json.dumps({'demo':demo,**source_info,'right_grip_delta_by_condition':
                {x['condition']:(round(x['first_minus_current'][11],3) if 'first_minus_current' in x else x['rejected']) for x in result['conditions']}}),flush=True)
    with args.output.open('x') as f:
        json.dump({'scope':'Offline counterfactual diagnostics, not real demonstrations or success evidence',
                   'motor_commands_sent':False,'checkpoint':str(args.checkpoint),
                   'source':str(args.scene or args.trial),'results':output},f,indent=2)


if __name__=='__main__':main()
