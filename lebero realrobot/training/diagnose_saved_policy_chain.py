"""GPU offline inference and cached prediction audit. No robot or camera I/O."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import cv2
from infer_tape_temporal import TimestampedTapeInference
from tape_time_alignment import TimestampHistoryBuffer


def native(x):
    return x.numpy()*np.array([100]*5+[50]+[100]*5+[50])+np.array([0]*5+[50]+[0]*5+[50])


def main():
    root=Path(__file__).resolve().parent
    out=root/'closed_loop_chain_20260921_v1';out.mkdir(exist_ok=False)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    pack=torch.load(root/'tape_gripper_rate_windows_20260921_v1/frozen_proposals.pt',map_location='cpu',weights_only=False)
    meta=torch.load(root/'tape_four_episodes_225720_v1/real_cache.pt',map_location='cpu',weights_only=False)
    print('CACHE_METADATA',type(meta).__name__,list(meta)[:12],flush=True)
    eps=meta['episodes']
    report=dict(scope='Offline saved observations; no execution, no rollout/success estimate',robot_commands_sent=False,
        latest_candidate_note='Rate-aug run selected step 0, not accepted. Diagnostic hybrid = parent non-gripper + balanced step600 gripper.',
        parent=pack['parent'],candidate=pack['candidate'],profiles={},windows=[])
    rows=[[json.loads(x) for x in (root.parent/'data'/ep['recording']/'trajectory.jsonl').read_text().splitlines()] for ep in eps]
    for profile,c in pack['cache']['dev'].items():
        base,cand,target=(native(c[k]) for k in ('baseline','candidate','target'))
        hybrid=base.copy();hybrid[...,[5,11]]=cand[...,[5,11]]
        rs={}
        for name,pred in [('parent',base),('coupled_step600',cand),('isolated_gripper',hybrid)]:
            err=np.abs(pred-target)
            rs[name]=dict(windows=len(err),first_mae=float(err[:,0].mean()),chunk_mae=float(err.mean()),
                horizon_mae=err.mean((0,2)).tolist(),joint_mae=err.mean((0,1)).tolist(),
                first_joint_mae=err[:,0].mean(0).tolist(),gripper_mae=float(err[...,[5,11]].mean()))
        report['profiles'][profile]=rs
        if profile not in ('recorded','dev_6p5_9'):continue
        for idx,(ei,j) in enumerate(c['pairs']):
            ep=eps[ei]
            if (ep['recording'].endswith('225720') and j==239) or (ep['recording'].endswith('165240') and j==170):
                r=rows[ei]
                state=lambda k: [r[k]['follower_actual'][s][joint] for s in ('left','right') for joint in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')]
                report['windows'].append(dict(profile=profile,episode=ep['recording'],frame=j,
                    time=r[j]['t'],mapping=ep['mapping'],target=target[idx].tolist(),parent=base[idx].tolist(),
                    isolated_gripper=hybrid[idx].tolist(),
                    actual_before_each_command=[state(j+k) for k in range(8)],actual_next_sample=[state(j+k+1) for k in range(8)],
                    sample_times_s=[r[j+k]['t']-r[j]['t'] for k in range(9)],
                    feedback_scope='Actual states follow HUMAN demo commands, not these counterfactual model outputs.'))
    # Re-run latest baseline/candidate on genuine executed-trial images.
    # Frozen virtual clock is ONLY for offline historical alignment; returned
    # freshness flags/latencies are discarded and cannot certify live operation.
    policies=[(name,TimestampedTapeInference(Path(path),device='cuda')) for name,path in [('parent',pack['parent']),('coupled_step600',pack['candidate'])]]
    trial=root.parent/'data/tape_model_closedloop_qualification_20260919_c'
    obs=[json.loads(x) for x in (trial/'control.jsonl').read_text().splitlines() if json.loads(x)['event']=='observation']
    buffer=TimestampHistoryBuffer();predictions=[]
    for r in obs:
        for role,cam in r['camera'].items():
            bgr=cv2.imread(str(trial/role/f"{r['frame']:06d}.png"))
            if bgr is None:raise ValueError('Missing actual recorded frame')
            buffer.add_camera(role,cam['sequence'],cam['received_monotonic'],cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        now=r['host_sample_monotonic'];buffer.add_state(now,r['native_state'])
        if r['frame']<9:continue
        result=dict(frame=r['frame'],actual=r['native_state'],predictions={})
        for name,policy in policies:
            try:
                rr=policy.predict_buffer(buffer,now=now,clock=lambda:now)
                a=rr['raw_actions'];q=np.array(r['native_state'])
                result['predictions'][name]=dict(actions=a.tolist(),first_delta=(a[0]-q).tolist(),
                    max_raw_overshoot=rr['raw_domain_overshoot_native'],alignment=rr['alignment'])
            except ValueError as exc:result['predictions'][name]=dict(rejected=str(exc))
        if all('actions' in v for v in result['predictions'].values()):
            a=np.array(result['predictions']['parent']['actions']);b=np.array(result['predictions']['coupled_step600']['actions']);a[:,[5,11]]=b[:,[5,11]]
            lo=np.array([-100]*5+[0]+[-100]*5+[0])
            result['predictions']['isolated_gripper']=dict(actions=a.tolist(),first_delta=(a[0]-np.array(r['native_state'])).tolist(),
                 max_raw_overshoot=float(np.maximum(np.maximum(lo-a,a-100),0).max()))
        predictions.append(result)
    report['counterfactual_saved_trial']=predictions
    report['counterfactual_caveat']='Current weights on OLD captured states/images, NOT states produced by current weights; no closed-loop success claim. Offline virtual-clock freshness flags discarded.'
    (out/'policy_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(profiles=report['profiles'],trial=[dict(frame=r['frame'],models={n:{k:v[k] for k in ('first_delta','max_raw_overshoot','rejected') if k in v} for n,v in r['predictions'].items()}) for r in predictions]),indent=2),flush=True)


if __name__=='__main__':main()
