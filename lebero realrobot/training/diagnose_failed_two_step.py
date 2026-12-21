"""Offline saved-image input substitutions. Never executable robot actions."""
import json,sys
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent/'local_runtime'))
from tape_time_alignment import TimestampHistoryBuffer
from tape_candidate_trial_adapter import CandidateTrialPolicy
from so101_wam import normalize,denormalize

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'probe_output/user_inference_20260921_161543_2418742_k2'
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')

def image(p):
    a=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)
    if a is None:raise ValueError(str(p))
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)

def pose(r,key):return [r[key][s][j] for s in ('left','right') for j in JOINTS]

@torch.inference_mode()
def inputs(engine,b,t):
    plan=b.aligned(t)
    engine.prepare_packets([(r,b.cameras[r][i]) for r in ('global','wrist') for i in plan['camera_indices'][r]])
    vv=[];ss=[]
    for r in ('global','wrist'):
        keys=[(r,b.cameras[r][i]['sequence'],b.cameras[r][i]['time']) for i in plan['camera_indices'][r]]
        vv.append(torch.stack([engine._feature_cache[k][0] for k in keys]))
        ss.append(torch.stack([engine._feature_cache[k][1] for k in keys]))
    q=np.array([b.states[i]['payload'] for i in plan['state_indices']],dtype=np.float32)
    return torch.stack(vv,1)[None],torch.stack(ss,1)[None],normalize(torch.tensor(q))[None],torch.tensor(plan['timing'],dtype=torch.float32)[None],q[-1]

@torch.inference_mode()
def predict(engine,x):
    v,sp,s,dt,q=x
    pred,_=engine.model(v,s,torch.ones(1,dtype=torch.long),sp,dt)
    return denormalize(pred)[0].numpy()

def desc(pred,q,target=None):
    d=dict(left_shoulder_delta=(pred[:,1]-q[1]).tolist(),right_shoulder_delta=(pred[:,7]-q[7]).tolist(),first_action=pred[0].tolist())
    if target is not None:
        d.update(first_mae=float(abs(pred[0]-target[0]).mean()),chunk_mae=float(abs(pred-target).mean()),left_shoulder_target_delta=(target[:,1]-q[1]).tolist())
    return d

def main():
    torch.set_num_threads(6);cv2.setNumThreads(1)
    p=CandidateTrialPolicy(ROOT/'probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt',ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    events=[json.loads(s) for s in (RUN/'control.jsonl').read_text().splitlines()]
    report=dict(scope='Offline recorded images. Input-swapped combinations are counterfactual, not labels or executable actions. Missing intermediate camera images prevent exact reconstruction of independent-ring inference.',robot_commands_sent=False,live={},demos=[],skipped=[])
    live_inputs={}
    for frame in (5,11,20,40,67):
        rows=[]
        for r in events:
            rows.append(r)
            if r['event']=='observation' and r['frame']==frame:break
        b=TimestampHistoryBuffer();states={}
        for r in rows:
            if r['event'] in ('observation','independent_state_observation'):states[r['host_sample_monotonic']]=r['native_state']
            if r['event']=='observation':
                for role,c in r['camera'].items():b.add_camera(role,c['sequence'],c['received_monotonic'],image(RUN/role/f"{r['frame']:06d}.png"))
        for t,q in sorted(states.items()):b.add_state(t,q)
        try:x=inputs(p.engine,b,max(states))
        except ValueError as exc:report['skipped'].append(dict(frame=frame,error=str(exc)));continue
        live_inputs[frame]=x;pred=predict(p.engine,x);report['live'][str(frame)]=desc(pred,x[-1])
        logged=next((r['response']['raw_actions'] for r in events if r['event']=='prediction' and r['frame']==frame),None)
        if logged is not None:report['live'][str(frame)]['max_difference_from_logged']=float(abs(pred-np.array(logged)).max())
    lv=live_inputs[min(live_inputs)]
    mapping={'global':'right_wrist','wrist':'front'}
    for name in ('154233','165240','165406','225720'):
        folder=ROOT/'recordings'/('trajectory_20260919_'+name)
        rr=[json.loads(s) for s in (folder/'trajectory.jsonl').read_text().splitlines()]
        qq=np.array([pose(r,'follower_actual') for r in rr]);aa=np.array([pose(r,'follower_goal') for r in rr])
        onset=next((i for i in range(8,80) if aa[i,1]-qq[i,1]>.75),16)
        for anchor in sorted(set((8,16,32,onset))):
            p.engine._feature_cache.clear() # Camera sequences are episode-local.
            b=TimestampHistoryBuffer()
            for i,r in enumerate(rr[:anchor+1]):
                b.add_state(r['sampled_monotonic'],pose(r,'follower_actual'))
                for physical,stored in mapping.items():
                    c=r['camera'][stored]
                    b.add_camera(physical,c['sequence'],c['captured_monotonic'],image(folder/r['images'][stored]))
            t=rr[anchor]['sampled_monotonic']
            try:x=inputs(p.engine,b,t)
            except ValueError as exc:report['skipped'].append(dict(demo=name,anchor=anchor,error=str(exc)));continue
            pred=predict(p.engine,x);target=aa[anchor:anchor+8]
            d=dict(demo=name,anchor=anchor,seconds=rr[anchor]['t']-rr[0]['t'],actual=desc(pred,x[-1],target),swaps={})
            for label,global_swap,wrist_swap,state_swap in [('global',1,0,0),('wrist',0,1,0),('both_images',1,1,0),('state',0,0,1),('timing',0,0,0)]:
                v,sp,s,dt,q=[z.clone() if isinstance(z,torch.Tensor) else z.copy() for z in x]
                if global_swap:v[:,:,0]=lv[0][:,:,0];sp[:,:,0]=lv[1][:,:,0]
                if wrist_swap:v[:,:,1]=lv[0][:,:,1];sp[:,:,1]=lv[1][:,:,1]
                if state_swap:s=lv[2];q=lv[-1]
                if label=='timing':dt=lv[3]
                hp=predict(p.engine,(v,sp,s,dt,q))
                d['swaps'][label]=dict(left_shoulder_delta=(hp[:,1]-q[1]).tolist(),first_action_shift_mae=float(abs(hp[0]-pred[0]).mean()))
            report['demos'].append(d)
    out=ROOT/'probe_output/failed_two_step_diagnosis_20260921.json'
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
