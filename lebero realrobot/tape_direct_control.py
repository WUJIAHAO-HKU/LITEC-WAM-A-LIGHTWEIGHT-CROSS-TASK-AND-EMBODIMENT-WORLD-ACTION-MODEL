"""Direct model-goal admission using demonstrated command semantics.

No body-joint clipping, incremental target integration, or trajectory replay.
Empirical limits REJECT suspicious proposals; they do not certify task safety.
Clutch/torque limits remain conservative for autonomous gripper contact.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from tape_model_control import ProposalGuard, LOW, HIGH
from tape_observation_timing import validate_action_freshness
from tape_verified_stop import SIDES, JOINTS

BODY=np.array([i for i in range(12) if i not in (5,11)])


def build_profile(folders):
    starts=[];gaps=[];steps=[];sources=[]
    for folder in folders:
        folder=Path(folder)
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        if not meta['complete'] or len(rows)!=meta['sample_count']:
            raise ValueError('Incomplete demonstration')
        q=np.array([[r['follower_actual'][s][j] for s in SIDES for j in JOINTS] for r in rows])
        a=np.array([[r['follower_goal'][s][j] for s in SIDES for j in JOINTS] for r in rows])
        for values in (q,a):
            if not np.isfinite(values).all() or np.any(values<LOW) or np.any(values>HIGH):
                raise ValueError('Demonstration outside calibrated domain')
        starts.append(q[0]);gaps.append(abs(a-q));steps.append(abs(np.diff(a,axis=0)))
        sources.append(dict(recording=folder.name,frames=len(rows)))
    gap99=np.quantile(np.concatenate(gaps),.99,axis=0)
    step99=np.quantile(np.concatenate(steps),.99,axis=0)
    return dict(schema='teleop_direct_admission_v1',sources=sources,
        initial_reference=np.median(starts,axis=0).tolist(),initial_tolerance=8.,
        goal_gap_limit=np.clip(gap99+2.,6.,18.).tolist(),
        goal_step_limit=np.clip(step99+1.,4.,10.).tolist(),
        demonstrated_gap_p99=gap99.tolist(),demonstrated_step_p99=step99.tolist(),
        scope='Empirical admission only; no replay, no safety certification or success claim')


class DirectModelGoalGuard(ProposalGuard):
    def __init__(self,initial,gripper_config,profile):
        super().__init__(initial,gripper_config)
        if profile.get('schema')!='teleop_direct_admission_v1':raise ValueError('Unknown direct profile')
        self.reference=self.pose(profile['initial_reference'])
        self.gap=np.asarray(profile['goal_gap_limit'],dtype=float)
        self.step=np.asarray(profile['goal_step_limit'],dtype=float)
        self.start_tolerance=float(profile['initial_tolerance'])
        for values,maximum in ((self.gap,18.),(self.step,10.)):
            if values.shape!=(12,) or not np.isfinite(values).all() or np.any(values<=0) or np.any(values>maximum):
                raise ValueError('Invalid empirical admission limits')
        if not 0<self.start_tolerance<=8:raise ValueError('Invalid start tolerance')
        self.committed=False;self.stalls={};self.tracking_status={}

    def check_start(self,q):
        delta=abs(self.pose(q)-self.reference)
        if delta.max()>self.start_tolerance:
            i=int(delta.argmax())
            raise ValueError(f'Task start differs from demonstrations: {SIDES[i//6]}/{JOINTS[i%6]} delta={delta[i]:.3f}; restore task pose, do not auto-drive from diagnostic pose')

    def check_body_proposal(self,chunk,measured):
        """Side-effect-free admission; never advances gripper contact state."""
        q=self.pose(measured);a=np.asarray(chunk,dtype=float)
        if a.shape!=(8,12) or not np.isfinite(a).all() or np.any(a<LOW) or np.any(a>HIGH):
            raise ValueError('Invalid/out-of-domain raw action chunk')
        if not self.committed:self.check_start(q)
        requested=a[0].copy()
        # Reject rather than silently rewrite an excessive model body command.
        for name,error,limit in (
            ('proposed goal gap',abs(requested-q),self.gap),
            ('proposed command jump',abs(requested-self.last),self.step),
            ('measured tracking error',abs(self.last-q),self.gap)):
            bad=BODY[error[BODY]>limit[BODY]+1e-9]
            if len(bad):
                i=int(bad[0]);raise ValueError(f'{name}: {SIDES[i//6]}/{JOINTS[i%6]} {error[i]:.3f} > {limit[i]:.3f}')

    def propose(self,chunk,measured,observations,now):
        validate_action_freshness(observations,now)
        self.check_body_proposal(chunk,measured)
        q=self.pose(measured);requested=np.asarray(chunk,dtype=float)[0].copy()
        # A sustained, nonmoving body joint with meaningful error is a stop,
        # not a request to integrate extra force. Small static offsets aren't
        # treated as a requirement to wait for exact encoder convergence.
        if self.committed:
            for i in BODY:
                error=self.last[i]-q[i]
                old=self.stalls.get(int(i))
                if abs(error)<=3.:
                    self.stalls.pop(int(i),None)
                elif old is None or np.sign(error)!=old[2] or abs(q[i]-old[1])>.25:
                    self.stalls[int(i)]=(now,float(q[i]),float(np.sign(error)))
                elif now-old[0]>1.5:
                    raise ValueError(f'Sustained body-joint stall: {SIDES[i//6]}/{JOINTS[i%6]}')
        contact={}
        for side,index,clutch in zip(SIDES,(5,11),self.grippers):
            decision=clutch.update(leader=requested[index],desired=requested[index],follower=q[index])
            requested[index]=decision.target
            contact[side]=dict(event=decision.event,latched=clutch.latched,contact_adjusted_target=decision.target)
        self.tracking_status=dict(mode='direct_absolute_goal',body_goals_unchanged=True,
            max_body_goal_gap=float(abs(requested[BODY]-q[BODY]).max()))
        return self.pose(requested),contact

    def commit(self,sent):
        super().commit(sent);self.committed=True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recordings',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with args.output.open('x',encoding='utf-8') as f:json.dump(build_profile(args.recordings),f,indent=2)
