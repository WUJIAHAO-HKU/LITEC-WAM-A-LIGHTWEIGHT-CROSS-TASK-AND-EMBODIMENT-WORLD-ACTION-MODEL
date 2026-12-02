"""Teacher-forced action diagnostics, split by measured/commanded motion events.

These subsets are NOT physical contact or success labels and do not simulate
closed-loop dynamics. They prevent long stationary tails hiding grasp errors.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from so101_wam import denormalize
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from train_tape_episodes import episode_pairs


def summarize(pred,target,current,mask,frame_ids):
    if not mask.any(): return {'windows':0}
    pred,target,current=pred[mask],target[mask],current[mask]
    error=(pred-target).abs()
    first=error[:,0]
    worst_values,worst=first.amax(1).topk(min(5,len(first)))
    lower=pred.new_tensor([-100]*5+[0]+[-100]*5+[0])
    upper=torch.full_like(lower,100.)
    overshoot=(pred-pred.clamp(lower,upper)).abs().amax((1,2))
    return {'windows':int(mask.sum()),'action_mae':float(error.mean()),
        'first_mae':float(first.mean()),'first_joint_error_p95':float(first.flatten().quantile(.95)),
        'first_joint_error_max':float(first.max()),'gripper_mae':float(error[...,[5,11]].mean()),
        'left_first_mae':float(first[:,:6].mean()),'right_first_mae':float(first[:,6:].mean()),
        'first_delta_max':float((pred[:,0]-current).abs().max()),
        'max_domain_overshoot':float(overshoot.max()),'rejected_chunks_over_2':int((overshoot>2).sum()),
        'worst_frame_ids':frame_ids[mask][worst].tolist(),'worst_first_joint_errors':worst_values.tolist()}


@torch.no_grad()
def evaluate(checkpoint,data):
    model,saved=load_policy(checkpoint);model.eval();episodes=[]
    for i,ep in enumerate(data.episodes):
        pairs=episode_pairs(data,[i]);preds=[];labels=[];states=[];future_states=[]
        for start in range(0,len(pairs),64):
            v,s,t,a,f,q,sp=data.batch(pairs[start:start+64])
            extra={'spatial':sp} if getattr(model,'model_variant',None)=='spatial_tape_v1' else {}
            pred=model.flow_prediction(model(v,s,t,**extra))
            preds.append(denormalize(pred).cpu());labels.append(denormalize(a).cpu())
            states.append(denormalize(s[:,-1]).cpu());future_states.append(denormalize(q).cpu())
        pred=torch.cat(preds);a=torch.cat(labels);s=torch.cat(states);q=torch.cat(future_states)
        ids=torch.tensor([t for _,t in pairs]);delta=a-s[:,None]
        left=delta[...,:5].abs().amax((1,2))>3
        right=delta[...,6:11].abs().amax((1,2))>3
        close_left=delta[...,5].amin(1)<-2
        close_right=delta[...,11].amin(1)<-2
        opening=delta[...,[5,11]].amax((1,2))>2
        measured_motion=(q-s[:,None]).abs().amax((1,2))>2
        subsets={'all':torch.ones(len(ids),dtype=torch.bool),
            'start_first_32_windows':ids<data.c-1+32,
            'left_gripper_closing_command':close_left,
            'right_gripper_closing_command':close_right,
            'gripper_opening_command':opening,
            'both_arms_motion_command':left & right,
            'measured_motion':measured_motion,
            'near_stationary':~measured_motion}
        if data.fit_intervals is not None:
            lo,hi=data.fit_bounds(i)
            subsets.update({'operator_wait_before_onset':ids<lo,
                'real_motion_onset_first_8_windows':(ids>=lo) & (ids<lo+8),
                'retained_task_interval':(ids>=lo) & (ids<hi),
                'trailing_operator_idle':ids>=hi})
        metrics={name:summarize(pred,a,s,mask,ids) for name,mask in subsets.items()}
        # Equal-duration bins provide readable phase-local failures without pretending
        # an automatically detected gripper closure is an actual successful grasp.
        n=len(ep['state'])
        for b in range(5):
            mask=(ids>=int(n*b/5)) & (ids<int(n*(b+1)/5))
            metrics[f'temporal_bin_{b+1}_of_5']=summarize(pred,a,s,mask,ids)
        episodes.append({'recording':ep['recording'],'metrics':metrics,
            'recording_duration_s':float(ep['time'][-1]-ep['time'][0])})
    result={'checkpoint':str(checkpoint),'step':saved['step'],'episodes':episodes}
    print(json.dumps({'checkpoint':str(checkpoint),'step':saved['step'],
        'start_first_mae':[x['metrics']['start_first_32_windows']['first_mae'] for x in episodes],
        'moving_first_mae':[x['metrics']['measured_motion']['first_mae'] for x in episodes]}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','spatial','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,action='append',required=True)
    p.add_argument('--intervals',type=Path,default=Path(__file__).with_name('tape_idle_training_intervals.json'))
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data=SpatialData(args.cache,args.spatial,intervals=args.intervals)
    results=[evaluate(path,data) for path in args.checkpoint]
    with args.output.open('x') as out:
        json.dump({'scope':'Teacher-forced fitting diagnostics on the supplied real demonstrations',
            'full_untrimmed_windows_evaluated':True,'reviewed_interval_subsets':data.fit_intervals,
            'units':'LeRobot native normalized control units, NOT degrees',
            'subset_warning':'Command and measured-motion proxies; NOT annotated contact, handoff, or success events.',
            'real_world_success':'NOT EVALUATED','robot_commands_sent':False,'checkpoints':results},out,indent=2)


if __name__=='__main__':main()
