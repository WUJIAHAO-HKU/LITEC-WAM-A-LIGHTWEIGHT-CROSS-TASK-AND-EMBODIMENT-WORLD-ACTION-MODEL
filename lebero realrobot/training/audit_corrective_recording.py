"""Read-only integrity audit of real tape-in demonstrations; no success inference."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
ROLES=('right_wrist','front')  # visually verified global, wrist


def audit(folder):
    folder=Path(folder)
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    rows=[json.loads(s) for s in (folder/'trajectory.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if not meta['complete'] or len(rows)!=meta['sample_count'] or len(rows)<30:
        raise ValueError('Incomplete recording')
    if [meta['camera_mapping'][r] for r in ROLES]!=[3,2]:
        raise ValueError('Physical camera mapping changed; requires visual review')
    q=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    a=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    low=np.array([-100]*5+[0]+[-100]*5+[0])
    for values in (q,a):
        if not np.isfinite(values).all() or (values<low).any() or (values>100).any():
            raise ValueError('Invalid native measured/commanded joint values')
    ts=np.array([r['t'] for r in rows]);dt=np.diff(ts)
    if not np.isfinite(ts).all() or (dt<=0).any():raise ValueError('Invalid timestamps')
    views={}
    for role in ROLES:
        sequences=[];ages=[]
        for i,row in enumerate(rows):
            if row['frame_index']!=i or role not in row['images']:
                raise ValueError('Missing or reordered frame')
            p=(folder/row['images'][role]).resolve()
            if folder.resolve() not in p.parents:raise ValueError('Image path outside recording')
            rgb=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)
            if rgb is None or rgb.shape!=(480,640,3):raise ValueError('Bad recorded image')
            entry=row['camera'][role]
            sequences.append(entry['sequence'])
            ages.append(row['sampled_monotonic']-entry['captured_monotonic'])
        if np.any(np.diff(sequences)<0) or not np.isfinite(ages).all():
            raise ValueError('Camera clock/sequence invalid')
        views[role]={'decoded_images':len(rows),'unique_sequences':len(set(sequences)),
            'receipt_age_min_s':float(min(ages)),'receipt_age_max_s':float(max(ages))}
    report={'recording':folder.name,'frames':len(rows),'duration_s':float(ts[-1]-ts[0]),
        'sample_interval_quantiles_s':np.quantile(dt,[0,.5,.95,1]).tolist(),
        'views':views,'measured_first_state':q[0].tolist(),
        'max_goal_minus_measured_native':float(np.abs(a-q).max()),
        'first_frames_with_goal_motion_over_1':np.where(np.abs(a-q[0]).max(1)>1)[0][:12].tolist(),
        'scope':'Real demonstration integrity only; not autonomous task success',
        'robot_commands_sent':False}
    return rows,meta,report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.folder)[2],indent=2))
