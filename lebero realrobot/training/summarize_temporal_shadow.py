"""Compare raw read-only proposals with measured demo motion magnitudes."""
import argparse
import json
from pathlib import Path
import numpy as np
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
NAMES=[s+'/'+j for s in ('left','right') for j in JOINTS]
RECORDINGS=('trajectory_20260919_154233','trajectory_20260919_165240',
            'trajectory_20260919_165406','trajectory_20260919_225720')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--recordings',type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(x) for x in (a.capture/'temporal_shadow.jsonl').read_text().splitlines() if x.strip()]
    states={r['host_sample_monotonic']:r['native_state'] for r in
            [json.loads(x) for x in (a.capture/'timestamped_samples.jsonl').read_text().splitlines() if x.strip()]}
    if not rows:raise ValueError('No evaluated proposals')
    raw=np.asarray([r['raw_actions'] for r in rows]);q=np.asarray([states[r['alignment']['action_anchor']] for r in rows])
    first=raw[:,0]-q;adj=np.diff(raw,axis=1)
    low=np.array([-100]*5+[0]+[-100]*5+[0])
    overshoot=np.maximum(np.maximum(low-raw,raw-100),0).max(axis=(1,2))
    demo_first=[];demo_adj=[];windows=0
    for name in RECORDINGS:
        entries=[json.loads(x) for x in (a.recordings/name/'trajectory.jsonl').read_text().splitlines() if x.strip()]
        actions=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in JOINTS] for r in entries])
        actual=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in JOINTS] for r in entries])
        for t in range(4,len(entries)-8):
            demo_first.append(np.abs(actions[t]-actual[t]));demo_adj.append(np.abs(np.diff(actions[t:t+8],axis=0)).max(axis=0));windows+=1
    first_limit=np.quantile(demo_first,.99,axis=0);adj_limit=np.quantile(demo_adj,.99,axis=0)
    first_excess=np.maximum(np.abs(first)-first_limit,0)
    adj_excess=np.maximum(np.abs(adj)-adj_limit,0)
    report=dict(proposals=len(rows),fresh_at_delivery=sum(r['delivery_freshness_passed'] for r in rows),
                zero_raw_overshoot=int((overshoot==0).sum()),max_raw_overshoot_native=float(overshoot.max()),
                max_first_change_native=float(np.abs(first).max()),
                max_action_step_native=float(np.abs(adj).max()),
                max_consecutive_first_proposal_change=float(np.abs(np.diff(raw[:,0],axis=0)).max()) if len(raw)>1 else 0.,
                inference_median_ms=float(np.median([r['inference_seconds'] for r in rows])*1000),
                inference_p95_ms=float(np.quantile([r['inference_seconds'] for r in rows],.95)*1000),
                measured_demo_windows=windows,
                first_change_above_demo_p99={NAMES[j]:float(first_excess[:,j].max()) for j in range(12) if first_excess[:,j].max()>0},
                action_step_above_demo_p99={NAMES[j]:float(adj_excess[:,:,j].max()) for j in range(12) if adj_excess[:,:,j].max()>0},
                scope='Numerical plausibility only, not collision checking, task correctness or success',robot_commands_sent=False)
    (a.capture/'motion_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
