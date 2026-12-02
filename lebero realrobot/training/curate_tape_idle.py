"""Propose transparent removal of leading operator wait / trailing idle only.

Never edits trajectories, retimes actions, generates labels or commands motors.
All original observations remain available for causal histories/world targets.
Inspect selected onset and tail images before accepting a training interval.
"""
import argparse
import json
from pathlib import Path
import numpy as np

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


def interval(q,a,context=5,horizon=8):
    # Require sustained expert request, not a solitary encoder fluctuation.
    demand=np.abs(a-q).max(1)>1.
    sustained=np.convolve(demand.astype(int),np.ones(3,dtype=int),mode='valid')==3
    starts=np.flatnonzero(sustained)
    starts=starts[starts>=context-1]
    if not len(starts):raise ValueError('No sustained onset; manual inspection required')
    start=int(starts[0])
    # Trailing inactivity uses CHANGE, not residual gripper preload error.
    lookahead=5
    changes=np.maximum(np.abs(q[lookahead:]-q[:-lookahead]).max(1),
                       np.abs(a[lookahead:]-a[:-lookahead]).max(1))
    moving=np.flatnonzero(changes>.8)
    if not len(moving):raise ValueError('No measured/commanded motion')
    last=int(moving[-1]+lookahead)
    stop=min(len(q)-horizon,last+21)  # Keep ~2 seconds of actual final hold.
    if stop-start<40:raise ValueError('Implausibly short retained task')
    return start,stop,last


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    entries=[]
    for suffix in ('154233','165240','165406'):
        name='trajectory_20260919_'+suffix
        rows=[json.loads(x) for x in (args.data_root/name/'trajectory.jsonl').read_text().splitlines()]
        q=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
        a=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
        start,stop,last=interval(q,a)
        entry={'recording':name,'total_frames':len(rows),'start_frame_inclusive':start,
            'stop_frame_exclusive':stop,'last_motion_frame':last,
            'start_time_s':rows[start]['t'],'stop_time_s':rows[stop-1]['t'],
            'original_duration_s':rows[-1]['t'],'original_windows':len(rows)-12,
            'retained_windows':stop-start,'first_real_command_delta':(a[start]-q[start]).tolist(),
            'inspect_frames':[0,max(0,start-5),start,start+8,last,stop-1,len(rows)-1]}
        entries.append(entry);print(json.dumps(entry),flush=True)
    with args.output.open('x') as out:
        json.dump({'schema':'tape_idle_intervals_v1','status':'proposal_requires_visual_review',
            'source_root':str(args.data_root),'episodes':entries,'robot_commands_sent':False,
            'action_labels_modified':False,'timeline_retimed':False,
            'scope':'Only fit-window selection. Original current/past/future frame offsets unchanged.'},out,indent=2)


if __name__=='__main__':main()
