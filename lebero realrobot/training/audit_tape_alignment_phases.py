"""Read-only timestamp and stage-error audit. Never shift labels to optimize scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch

JOINTS=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
NAMES=[f'{side}/{j}' for side in ('left','right') for j in JOINTS]


def quantiles(values):
    v=np.asarray(values,dtype=float)
    return dict(count=len(v),min=float(v.min()),median=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(v.max())) if len(v) else dict(count=0)


def command_phase(rows,t):
    # Command transitions, NOT verified contact or successful grasp labels.
    if t==0:return 'start'
    a=rows[t]['follower_goal'];b=rows[t-1]['follower_goal'];labels=[]
    for side in ('left','right'):
        delta=a[side]['gripper']-b[side]['gripper']
        if delta<-.5:labels.append(side+'_closing')
        elif delta>.5:labels.append(side+'_opening')
    if labels:return '+'.join(labels)
    moving=any(abs(a[s][j]-b[s][j])>.5 for s in ('left','right') for j in JOINTS[:-1])
    return 'arm_moving' if moving else 'holding'


def recording_audit(ep,rows):
    times=np.array([r['sampled_monotonic'] for r in rows]);relative=np.array([r['t'] for r in rows])
    cams={}
    for physical,role in ep['mapping'].items():
        info=[r['camera'][role] for r in rows];ct=np.array([r['captured_monotonic'] for r in info]);seq=np.array([r['sequence'] for r in info])
        age=times-ct
        cams[physical]=dict(recorded_role=role,age_ms=quantiles(age*1000),
            after_sample_timestamp_count=int((age < -1e-7).sum()),same_timestamp_count=int((abs(age)<1e-7).sum()),
            repeated_sequence_count=int((np.diff(seq)==0).sum()),sequence_reversals=int((np.diff(seq)<0).sum()))
    q=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    a=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    events=[dict(frame=i,t=r['t'],events=r['events']) for i,r in enumerate(rows) if r.get('events')]
    return dict(recording=ep['recording'],frames=len(rows),interval_ms=quantiles(np.diff(times)*1000),
        relative_vs_monotonic_offset_spread_ms=float(np.ptp(times-relative)*1000),cameras=cams,
        state_command_gap_by_joint=np.mean(abs(q-a),axis=0).tolist(),
        gripper_command_extrema={s:[float(a[:,j].min()),float(a[:,j].max())] for s,j in [('left',5),('right',11)]},
        events=events,precise_state_time_rows=sum('follower_read_completed_monotonic' in r for r in rows),
        precise_command_time_rows=sum('goal_write_started_monotonic' in r for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    model=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    recordings=[recording_audit(e,r) for e,r in zip(data.episodes,temporal.rows)]
    windows=[];all_errors={}
    with torch.no_grad():
        for profile in ('nominal','recorded'):
            for split in ('train','dev'):
                pairs=pools[profile][split];errors=[]
                for start in range(0,len(pairs),32):
                    selected=pairs[start:start+32];v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,selected,profile)
                    pred=model(v,s,t,sp,dt)[0]
                    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50]);err=((pred-actions).abs()*scale).cpu().numpy()
                    errors.append(err)
                    for n,(ei,j) in enumerate(selected):
                        row=temporal.rows[ei][j]
                        plan=temporal.plans[profile][(ei,j)] if profile!='nominal' else None
                        camera_indices=[ids[-1] for ids in plan['camera']] if plan else [j,j]
                        image_refs={}
                        for physical,idx in zip(('global','wrist'),camera_indices):
                            role=data.episodes[ei]['mapping'][physical]
                            image_refs[physical]=dict(row=idx,path=temporal.rows[ei][idx]['images'][role])
                        windows.append(dict(profile=profile,split=split,episode=ei,recording=data.episodes[ei]['recording'],
                            frame=j,t=row['t'],phase=command_phase(temporal.rows[ei],j),first_mae=float(err[n,0].mean()),
                            action_mae=float(err[n].mean()),gripper_mae=float(err[n,:,[5,11]].mean()),
                            first_joint_mae=err[n,0].tolist(),worst_joint=NAMES[int(err[n,0].argmax())],images=image_refs))
                e=np.concatenate(errors);all_errors[profile+'/'+split]=dict(windows=len(e),action_mae=float(e.mean()),
                    first_mae=float(e[:,0].mean()),first_joint_mae=e[:,0].mean(0).tolist(),horizon_mae=e.mean((0,2)).tolist())
    groups={}
    for profile in ('nominal','recorded'):
        for split in ('train','dev'):
            subset=[r for r in windows if r['profile']==profile and r['split']==split]
            for phase in sorted({r['phase'] for r in subset}):
                group=[r for r in subset if r['phase']==phase]
                groups[f'{profile}/{split}/{phase}']=dict(windows=len(group),
                    first_mae=float(np.mean([r['first_mae'] for r in group])),
                    gripper_mae=float(np.mean([r['gripper_mae'] for r in group])),
                    first_joint_mae=np.mean([r['first_joint_mae'] for r in group],axis=0).tolist())
    worst=sorted([r for r in windows if r['profile']=='recorded' and r['split']=='dev'],key=lambda x:x['first_mae'],reverse=True)[:20]
    result=dict(recordings=recordings,errors=all_errors,phase_errors=groups,worst_development_windows=worst,joints=NAMES,
        phase_scope='Command-transition proxies only; do not claim physical contact/success or named task completion stages.',
        label_semantics='Recorded follower_actual precedes follower_goal write in existing recorder code. Labels remain a[t:t+8].',
        timestamp_scope='Existing row timestamp comes from loop start; per-read/per-write hardware timings are absent in old recordings.',
        labels_shifted=False,test_evaluated=False,robot_commands_sent=False)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2));
    with (a.output/'windows.jsonl').open('w') as f:
        for row in windows:f.write(json.dumps(row)+'\n')
    print(json.dumps(dict(recordings=[dict(recording=r['recording'],cameras=r['cameras']) for r in recordings],errors=all_errors,
        worst=worst[:3])),flush=True)


if __name__=='__main__':main()
