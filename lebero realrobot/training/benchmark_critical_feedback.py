"""CPU microbenchmark on archived features; no live sensor or actuator timing."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from infer_tape_e2e import load_candidate
from audit_critical_feedback import without_feedback


def context_only(model, visual, state, task, spatial, timing):
    """Audit-only no-world path; verify numerically against feedback-zeroed output."""
    b=model.base
    residual=torch.stack([b.spatial_observation_adapter[i](spatial[:,:,i].flatten(2)) for i in range(2)],2)
    context=b.task_context(visual+residual,state,task)
    x=torch.cat((visual.flatten(2),state,timing),-1)
    gate=timing[..., [0,1,3,4,6]].amax(-1,keepdim=True).clamp(0,1)
    context=context+(model.adapter(x)*gate).mean(1)
    current=state[:,-1,None];condition=b.feedback_norm(context)
    return b.flow_prediction(dict(context=context,condition=condition,current=current,
        anchor=b.bound_action(current+b.anchor(condition).reshape(-1,b.horizon,12))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parent',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--hardware-scope',default='Server CPU, six Torch threads; not Windows deployment CPU')
    a=p.parse_args();torch.set_num_threads(6)
    model,_=load_candidate(a.checkpoint,'cpu',parent_override=a.parent,base_override=a.base)
    x=torch.load(a.fixture,map_location='cpu',weights_only=False)['inputs']
    values={'world_feedback_on':[],'context_only_off':[]};identity=0.
    with torch.inference_mode():
        for iteration in range(90):
            for name in (list(values) if iteration%2 else list(values)[::-1]):
                start=time.perf_counter()
                if name=='world_feedback_on':pred,out=model(*x)
                else:off=context_only(model,*x)
                elapsed=(time.perf_counter()-start)*1000
                if iteration>=10:values[name].append(elapsed)
        identity=float((off-without_feedback(model,out)).abs().max())
    if identity>1e-6:raise RuntimeError('Context-only benchmark does not reproduce zero-feedback intervention')
    result=dict(checkpoint=str(a.checkpoint),hardware_scope=a.hardware_scope,
        timing_scope='Cached features: temporal/spatial/timing, world feedback, action head. Excludes image encoding, USB, camera, serial, recording and physical response.',
        values_ms={n:dict(median=float(np.median(v)),p95=float(np.quantile(v,.95)),maximum=max(v),samples=len(v)) for n,v in values.items()},
        off_identity_error=identity,robot_commands_sent=False,execution_authorized=False)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
