"""Teacher-forced startup audit on real saved images/poses, never a robot rollout."""
import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from diagnose_stalled_tape_policy import demo_buffer
from diagnose_failed_two_step import inputs,predict,pose,image
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_action_chunk import ActionPrefix

BODY=np.array([0,1,2,3,4,6,7,8,9,10])
NAMES=[s+'/'+j for s in ('left','right') for j in
       ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')]


def summarize(rows):
    if not rows:return dict(windows=0)
    pred=np.array([r['prediction'] for r in rows]);target=np.array([r['target'] for r in rows])
    q=np.array([r['measured'] for r in rows]);error=abs(pred-target)
    joints={}
    for j,name in enumerate(NAMES):
        actual_delta=target[:,0,j]-q[:,j];pred_delta=pred[:,0,j]-q[:,j]
        active=abs(actual_delta)>1.
        joints[name]=dict(first_mae=float(error[:,0,j].mean()),
            error_by_slot=error[:,:,j].mean(0).tolist(),active_samples=int(active.sum()),
            active_median_expert_demand=float(np.median(abs(actual_delta[active]))) if active.any() else None,
            active_median_predicted_demand=float(np.median(abs(pred_delta[active]))) if active.any() else None,
            active_direction_agreement=float(np.mean(pred_delta[active]*actual_delta[active]>0)) if active.any() else None)
    return dict(windows=len(rows),first_mae=float(error[:,0].mean()),
        chunk_mae=float(error.mean()),body_first_mae=float(error[:,0,BODY].mean()),joints=joints)


def review_pair(old,fresh,q,previous,source_t,fresh_t,slot,limits):
    p=ActionPrefix(8 if slot>3 else 4)
    # Review-only fixture: no delivery-time validation is claimed. Review uses
    # original receipt anchors; live freshness cannot be tested on archived input.
    obs=[dict(host_sample_monotonic=source_t,camera={r:dict(received_monotonic=source_t)
                                                      for r in ('global','wrist')})]
    p.load(old,obs,source_t,anchor=source_t)
    for _ in range(slot):p.commit()
    r=p.review(fresh,fresh_t,previous,limits,measured=q,fresh_grippers=True)
    return dict(rejected=r['replace_prefix'],reasons=r['reasons'],
        opposing_joints=[NAMES[j] for j in r['veto_reversal_joint_indices']],
        difference_joints=[NAMES[j] for j in BODY if abs(old[slot,j]-fresh[0,j])>.5*limits[j]],
        same_time_old_slot=r['aligned_old_slot'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt')
    parser.add_argument('--recordings',type=Path,default=ROOT/'recordings')
    parser.add_argument('--profile',type=Path,default=ROOT/'probe_output/teleop_direct_execution_profile_20260921.json')
    parser.add_argument('--use-checkpoint-paths',action='store_true',help='Use server parent/base paths recorded in checkpoint')
    parser.add_argument('--max-offset',type=int,choices=(3,7),default=3)
    parser.add_argument('--full-reviewed',action='store_true',help='Evaluate all reviewed active frames, not only startup windows')
    parser.add_argument('--review',type=Path,default=Path(__file__).parent/'tape_e2e_data_review.json')
    parser.add_argument('--active-starts',type=Path,default=Path(__file__).parent/'tape_active_start_review_20260921.json')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(6);cv2.setNumThreads(1)
    checkpoint=args.checkpoint
    policy=CandidateTrialPolicy(checkpoint,None if args.use_checkpoint_paths else ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',
                               None if args.use_checkpoint_paths else ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    profile=json.loads(args.profile.read_text())
    limits=np.array(profile['goal_step_limit'])
    ranges=json.loads(args.review.read_text())['episodes'] if args.full_reviewed else None
    starts=json.loads(args.active_starts.read_text())['episodes'] if args.full_reviewed else None
    cached_image=lru_cache(maxsize=128)(image)
    out=dict(scope=__doc__,checkpoint=str(checkpoint),robot_commands_sent=False,weights_changed=False,
        limitation='Training demonstrations, not held-out success. Actual states follow expert actions, not model actions. '
                   'Review fixtures do not establish live freshness, transport timing or physical safety.',
        camera_mapping={'global':'right_wrist','wrist':'front'},full_reviewed=args.full_reviewed,
        maximum_offset=args.max_offset,episodes={},skipped=[])
    all_windows=[];all_pairs=[]
    for suffix in ('154233','165240','165406','225720'):
        name='trajectory_20260919_'+suffix;folder=args.recordings/name
        rows=[json.loads(s) for s in (folder/'trajectory.jsonl').read_text().splitlines() if s.strip()]
        q=np.array([pose(r,'follower_actual') for r in rows]);a=np.array([pose(r,'follower_goal') for r in rows])
        t=np.array([r['sampled_monotonic'] for r in rows])
        onset=next(i for i in range(8,min(100,len(rows)-8)) if np.all(a[i:i+3,2]<q[0,2]-2))
        start=max(8,onset-8);stop=min(len(rows)-8,onset+33)
        if args.full_reviewed:
            start=starts[name];stop=min(len(rows)-8,ranges[name]['stop_exclusive']-8)
        cached_image.cache_clear()
        policy.engine._feature_cache.clear();windows=[];predictions={}
        print('EPISODE',name,'startup_frames',start,stop,flush=True)
        for f in range(start,stop):
            try:
                b=demo_buffer(folder,rows,f,image_loader=cached_image);x=inputs(policy.engine,b,t[f]);pred=predict(policy.engine,x)
            except ValueError as exc:
                out['skipped'].append(dict(episode=name,frame=f,error=str(exc)));continue
            predictions[f]=pred
            windows.append(dict(frame=f,time_from_start=float(t[f]-t[0]),
                measured=q[f].tolist(),prediction=pred.tolist(),target=a[f:f+8].tolist()))
        pairs=[]
        for f in sorted(predictions):
            for slot in range(1,args.max_offset+1):
                g=f+slot
                if g not in predictions:continue
                result=review_pair(predictions[f],predictions[g],q[g],a[g-1],t[f],t[g],slot,limits)
                reference=review_pair(a[f:f+8],a[g:g+8],q[g],a[g-1],t[f],t[g],slot,limits)
                pairs.append(dict(source_frame=f,fresh_frame=g,slot=slot,
                    elapsed_s=float(t[g]-t[f]),left_shoulder_actual_change=float(q[g,1]-q[f,1]),
                    left_elbow_actual_change=float(q[g,2]-q[f,2]),model=result,expert_reference=reference,
                    cached_body_mae_vs_recorded_goal=float(abs(predictions[f][slot]-a[g])[BODY].mean()),
                    fresh_body_mae_vs_recorded_goal=float(abs(predictions[g][0]-a[g])[BODY].mean()),
                    exact_same_recorded_target_model_difference=(predictions[f][slot]-predictions[g][0]).tolist()))
        score=summarize(windows)
        out['episodes'][name]=dict(onset_frame=onset,frame_range=[start,stop],metrics=score,windows=windows,pairs=pairs)
        all_windows.extend(windows);all_pairs.extend(pairs)
        print('SCORE',name,'windows',len(windows),'first_mae',round(score['first_mae'],4),
              'pairs',len(pairs),'rejected',sum(r['model']['rejected'] for r in pairs),flush=True)
    out['overall']=summarize(all_windows)
    out['review_summary']={str(slot):dict(pairs=len(v),
        model_rejected=sum(r['model']['rejected'] for r in v),
        expert_rejected=sum(r['expert_reference']['rejected'] for r in v),
        model_reason_counts=dict(Counter(s for r in v for s in r['model']['reasons'])),
        model_difference_joints=dict(Counter(j for r in v for j in r['model']['difference_joints'])),
        model_opposition_joints=dict(Counter(j for r in v for j in r['model']['opposing_joints'])))
        for slot in range(1,args.max_offset+1) for v in [[r for r in all_pairs if r['slot']==slot]]}
    out['conflict_accuracy']={str(slot):dict(pairs=len(v),
        cached_body_mae=float(np.mean([r['cached_body_mae_vs_recorded_goal'] for r in v])) if v else None,
        fresh_body_mae=float(np.mean([r['fresh_body_mae_vs_recorded_goal'] for r in v])) if v else None,
        fresh_more_accurate=sum(r['fresh_body_mae_vs_recorded_goal']<r['cached_body_mae_vs_recorded_goal'] for r in v))
        for slot in range(1,args.max_offset+1) for v in [[r for r in all_pairs if r['slot']==slot and r['model']['rejected']]]}
    with args.output.open('x',encoding='utf-8') as stream:json.dump(out,stream,indent=2)
    print('SAVED',args.output,flush=True)
    policy.close()


if __name__=='__main__':main()
