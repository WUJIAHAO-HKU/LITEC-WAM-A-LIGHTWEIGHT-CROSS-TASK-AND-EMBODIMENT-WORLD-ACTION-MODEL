"""Saved RGB/state diagnostic. No robot connections, no synthetic action labels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnose_failed_two_step import inputs, predict, pose, image
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_time_alignment import TimestampHistoryBuffer

ROOT=Path(__file__).resolve().parents[1]
BODY=[0,1,2,3,4,6,7,8,9,10]


def live_buffer(events, run, frame):
    stop=next(i for i,r in enumerate(events) if r['event']=='observation' and r['frame']==frame)
    prefix=events[:stop+1]
    obs=[r for r in prefix if r['event']=='observation'][-16:]
    b=TimestampHistoryBuffer()
    for row in obs:
        for role,c in row['camera'].items():
            b.add_camera(role,c['sequence'],c['received_monotonic'],image(run/role/f"{row['frame']:06d}.png"))
    states={r['host_sample_monotonic']:r['native_state'] for r in prefix
            if r['event'] in ('observation','independent_state_observation')}
    for stamp,q in sorted(states.items())[-128:]:b.add_state(stamp,q)
    return b


def demo_buffer(folder,rows,anchor,*,image_loader=image):
    b=TimestampHistoryBuffer()
    for row in rows[max(0,anchor-16):anchor+1]:
        b.add_state(row['sampled_monotonic'],pose(row,'follower_actual'))
        for role,stored in (('global','right_wrist'),('wrist','front')):
            c=row['camera'][stored]
            b.add_camera(role,c['sequence'],c['captured_monotonic'],image_loader(folder/row['images'][stored]))
    return b


def describe(pred,q,target=None):
    out=dict(measured=q.tolist(),first_target=pred[0].tolist(),
             first_delta=(pred[0]-q).tolist(),body_delta_by_slot=(pred[:,BODY]-q[BODY]).tolist())
    if target is not None:
        out.update(first_mae=float(abs(pred[0]-target[0]).mean()),chunk_mae=float(abs(pred-target).mean()),
                   body_first_mae=float(abs(pred[0,BODY]-target[0,BODY]).mean()),
                   true_first_delta=(target[0]-q).tolist())
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt')
    parser.add_argument('--frames',type=int,nargs='+',default=[100,300,500,760])
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(6);cv2.setNumThreads(1)
    policy=CandidateTrialPolicy(args.checkpoint,
                               ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',
                               ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    events=[json.loads(s) for s in (args.run/'control.jsonl').read_text().splitlines()]
    report=dict(scope='Offline saved frames. Missing between-cycle RGB prevents exact replay of the independent camera ring. '
                      'Nearest demonstration and input swaps are diagnostics, NOT ground-truth actions for live states.',
                checkpoint=str(args.checkpoint),robot_commands_sent=False,weights_changed=False,live=[],demonstrations=[],skipped=[])
    latest_x=None
    available={r['frame'] for r in events if r['event']=='observation'}
    for frame in args.frames:
        if frame not in available:
            report['skipped'].append(dict(frame=frame,error='Frame not present in saved run'));continue
        policy.engine._feature_cache.clear()
        try:
            b=live_buffer(events,args.run,frame)
            x=inputs(policy.engine,b,b.states[-1]['time'])
        except ValueError as exc:
            report['skipped'].append(dict(frame=frame,error=str(exc)));continue
        pred=predict(policy.engine,x);latest_x=x
        logged=next((r['response']['raw_actions'] for r in events if r['event']=='prediction' and r['frame']==frame),None)
        row=dict(frame=frame,**describe(pred,x[-1]))
        if logged is not None:row['max_difference_from_logged']=float(abs(pred-np.array(logged)).max())
        report['live'].append(row)
        print('LIVE',frame,'delta',np.round(pred[0]-x[-1],2).tolist(),flush=True)
    if latest_x is None:raise RuntimeError('No valid saved input window')
    for suffix in ('154233','165240','165406','225720'):
        folder=ROOT/'recordings'/('trajectory_20260919_'+suffix)
        rows=[json.loads(s) for s in (folder/'trajectory.jsonl').read_text().splitlines()]
        qq=np.array([pose(r,'follower_actual') for r in rows]);aa=np.array([pose(r,'follower_goal') for r in rows])
        distance=abs(qq[:,BODY]-latest_x[-1][BODY]).mean(1)
        nearest=int(np.argmin(distance[8:-8]))+8
        for anchor in sorted(set((16,32,60,nearest))):
            policy.engine._feature_cache.clear()
            try:
                b=demo_buffer(folder,rows,anchor);x=inputs(policy.engine,b,b.states[-1]['time'])
            except ValueError as exc:
                report['skipped'].append(dict(demo=suffix,anchor=anchor,error=str(exc)));continue
            target=aa[anchor:anchor+8];pred=predict(policy.engine,x)
            record=dict(demo=suffix,anchor=anchor,nearest_body_pose=(anchor==nearest),
                        body_distance_from_live=float(distance[anchor]),actual=describe(pred,x[-1],target),swaps={})
            for mode in ('global','wrist','both_images','state','timing'):
                v,sp,s,dt,q=[z.clone() if isinstance(z,torch.Tensor) else z.copy() for z in x]
                if mode in ('global','both_images'):v[:,:,0]=latest_x[0][:,:,0];sp[:,:,0]=latest_x[1][:,:,0]
                if mode in ('wrist','both_images'):v[:,:,1]=latest_x[0][:,:,1];sp[:,:,1]=latest_x[1][:,:,1]
                if mode=='state':s=latest_x[2];q=latest_x[-1]
                if mode=='timing':dt=latest_x[3]
                swapped=predict(policy.engine,(v,sp,s,dt,q))
                record['swaps'][mode]=dict(first_target_shift=(swapped[0]-pred[0]).tolist(),
                                          body_first_shift_mae=float(abs(swapped[0,BODY]-pred[0,BODY]).mean()))
            report['demonstrations'].append(record)
            print('DEMO',suffix,anchor,'first_mae',round(record['actual']['first_mae'],3),flush=True)
    args.output.write_text(json.dumps(report,indent=2))
    print('SAVED',args.output,flush=True)


if __name__=='__main__':main()
