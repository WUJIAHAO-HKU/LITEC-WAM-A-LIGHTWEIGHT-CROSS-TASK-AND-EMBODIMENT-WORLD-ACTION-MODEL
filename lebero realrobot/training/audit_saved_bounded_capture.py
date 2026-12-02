"""Replay actual saved camera histories through old/new weights. No actuation.

Saved-time alignment is OFFLINE, never evidence of current sensor freshness.
No action ground truth is assigned to the unlabelled live capture.
"""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tape_time_alignment import TimestampHistoryBuffer
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_model_control import LOW,HIGH
from bounded_action import MODE


def load_buffer(folder):
    rows=[json.loads(x) for x in (folder/'control.jsonl').read_text().splitlines()]
    b=TimestampHistoryBuffer();states={}
    for r in rows:
        if r['event'] in ('observation','independent_state_observation'):
            states[r['host_sample_monotonic']]=r['native_state']
        if r['event']=='observation':
            for role,c in r['camera'].items():
                rgb=cv2.imdecode(np.fromfile(folder/role/f"{r['frame']:06d}.png",np.uint8),cv2.IMREAD_COLOR)
                if rgb is None:raise ValueError('Missing saved actual camera frame')
                b.add_camera(role,c['sequence'],c['received_monotonic'],cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
    for t,q in sorted(states.items()):b.add_state(t,q)
    return b,max(states),states[max(states)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('capture','baseline','candidate','parent','base','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(6);cv2.setNumThreads(1)
    b,t,q=load_buffer(a.capture);report={}
    for label,path in (('baseline',a.baseline),('candidate',a.candidate)):
        model=CandidateTrialPolicy(path,a.parent,a.base)
        mode=getattr(model.engine.model.base,'action_bound_mode',None)
        if label=='candidate' and mode!=MODE:raise RuntimeError('New output parameterization not loaded')
        r=model.engine.predict_buffer(b,now=t,clock=lambda:t+.04)
        pred=r['raw_actions'];over=np.maximum(np.maximum(LOW-pred,pred-HIGH),0)
        report[label]=dict(checkpoint=str(path),action_parameterization=mode,
            emitted_actions=pred.tolist(),first_delta=(pred[0]-q).tolist(),
            max_domain_overshoot=float(over.max()),
            illegal_entries=[dict(horizon=int(h),joint=int(j),value=float(pred[h,j])) for h,j in np.argwhere(over>0)])
        model.close();del model
    report.update(capture=str(a.capture),measured_state=q,has_action_labels=False,
        robot_commands_sent=False,scope='Offline saved-camera replay; NOT live freshness or successful-task validation')
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:{x:v for x,v in r.items() if x!='emitted_actions'} if isinstance(r,dict) else r
                      for k,r in report.items()},indent=2))


if __name__=='__main__':main()
