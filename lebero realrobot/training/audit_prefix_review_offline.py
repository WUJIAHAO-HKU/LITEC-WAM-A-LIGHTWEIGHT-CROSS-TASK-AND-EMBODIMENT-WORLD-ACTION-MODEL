"""Counterfactual controller audit on saved observations; NO hardware access.

Missing intermediate camera pixels are NOT synthesized. Windows failing the
unchanged temporal checks are reported/skipped. Recorded states are fixed,
so this is NOT a closed-loop simulation or evidence of task success.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'training/local_runtime'))
from diagnose_failed_two_step import image, inputs, predict
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_time_alignment import TimestampHistoryBuffer
from tape_action_chunk import ActionPrefix, review_cached_prefix
from tape_direct_control import DirectModelGoalGuard


def run(folder,policy):
    events=[json.loads(x) for x in (folder/'control.jsonl').read_text().splitlines()]
    profile=json.loads((ROOT/'probe_output/teleop_direct_execution_profile_20260921.json').read_text())
    config=json.loads((ROOT/'config.json').read_text())
    states={}
    buffer=TimestampHistoryBuffer()
    initial=next(r['pose'] for r in events if r['event']=='initial_readonly')
    guard=DirectModelGoalGuard(initial,config['autonomous_gripper'],profile)
    prefix=ActionPrefix(2)
    results=[];skipped=[];fresh_timings=[];stop=None;armed=False
    previous_state_stamp=-float('inf')
    for row in events:
        event=row['event']
        if event=='armed_seeded_pose_only':
            armed=True
            buffer=TimestampHistoryBuffer();states={};prefix.clear()
            guard=DirectModelGoalGuard(row['pose'],config['autonomous_gripper'],profile)
            previous_state_stamp=-float('inf')
            policy.engine._feature_cache.clear()
            continue
        if not armed:continue
        if event in ('observation','independent_state_observation'):
            stamp=row['host_sample_monotonic']
            if stamp > previous_state_stamp:
                buffer.add_state(stamp,row['native_state'])
                previous_state_stamp=stamp
        if event!='observation':continue
        frame=row['frame'];anchor=row['host_sample_monotonic']
        for role,c in row['camera'].items():
            buffer.add_camera(role,c['sequence'],c['received_monotonic'],image(folder/role/f'{frame:06d}.png'))
        started=time.perf_counter()
        try:
            x=inputs(policy.engine,buffer,anchor)
            fresh=predict(policy.engine,x)
        except ValueError as exc:
            skipped.append(dict(frame=frame,reason=str(exc)))
            prefix.clear()
            continue
        fresh_timings.append(time.perf_counter()-started)
        # Offline time checks use original host receipts, not today's clock.
        # Inference latency above is measured separately, not asserted live.
        live=[row];now=max(anchor+.04,prefix.next_due)
        previous=guard.last.copy();review=None
        try:
            guard.check_body_proposal(fresh,row['native_state'])
            reuse=prefix.active
            if reuse and prefix.discard_if_expired(live,now):reuse=False
            if reuse:
                _,reuse,review=review_cached_prefix(prefix,fresh,anchor,row['native_state'],
                                                    guard,live,lambda:now)
            if not reuse:prefix.load(fresh,live,now,anchor=anchor)
            chosen=prefix.selected_chunk(live,now)
            sent,_=guard.propose(chosen,row['native_state'],live,now)
            results.append(dict(frame=frame,review=review,used_cached_prefix=reuse,
                fresh_first=fresh[0].tolist(),chosen_first=chosen[0].tolist(),
                proposed_goal=sent.tolist(),previous_goal=previous.tolist(),
                max_body_step=float(abs(sent-previous)[[0,1,2,3,4,6,7,8,9,10]].max())))
            guard.commit(sent);prefix.commit()
        except ValueError as exc:
            stop=dict(frame=frame,reason=str(exc),review=review)
            break
    return dict(run=str(folder),scope='Fixed recorded states; counterfactual commands NEVER sent. '
                'Missing camera-ring pixels prevent exact online reconstruction. Not task success.',
                robot_commands_sent=False,steps_admitted=len(results),skipped_windows=skipped,
                timing_scope='Offline scheduling approximation: 40ms inference plus existing slot due time, not measured live delivery.',
                consistency_replacements=sum(bool(r['review'] and r['review']['replace_prefix']) for r in results),
                inference_seconds=dict(median=float(np.median(fresh_timings)),p95=float(np.quantile(fresh_timings,.95))) if fresh_timings else None,
                stop=stop,steps=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(6);cv2.setNumThreads(1)
    policy=CandidateTrialPolicy(ROOT/'probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt',
        ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',
        ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    report=run(args.run,policy)
    with args.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='steps'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
