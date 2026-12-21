"""Explicit offline diagnostic for saved live observations; never enables hardware.

Not the deferred automatic real-world evaluation. This has no action labels and
cannot establish task success, grasp correctness, or collision freedom.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from infer_tape_wam import TapeInPolicy
from audit_tape_saved_scene import rejected_output_diagnostic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    input_file=args.scene/'input_samples.jsonl'
    if not input_file.exists():input_file=args.scene/'shadow.jsonl'
    rows=[json.loads(x) for x in input_file.read_text().splitlines() if x.strip()]
    inputs=[]
    for idx,row in enumerate(rows):
        if row['sample']!=idx or row['motor_writes_sent'] is not False:raise ValueError('Unexpected diagnostic record')
        ids=row.get('frames',list(range(idx*5,idx*5+5)))
        if len(ids)!=5 or len(row['observations'])!=5:raise ValueError('Invalid history')
        streams=[]
        for role in ('global','wrist'):
            images=[]
            for k in ids:
                bgr=cv2.imread(str(args.scene/role/f'{k:06d}.png'))
                if bgr is None:raise ValueError('Missing saved image')
                images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            streams.append(images)
        state=np.asarray([o['native_state'] for o in row['observations']],dtype=np.float32)
        inputs.append((streams,state))
    result=[]
    for checkpoint in args.checkpoint:
        policy=TapeInPolicy(checkpoint)
        observations=[]
        for streams,state in inputs:
            diagnostic=rejected_output_diagnostic(policy,streams,state)
            try:
                prediction=policy.predict(*streams,state)
                accepted=True
                latent_finite=bool(np.isfinite(prediction['future_latent']).all())
                reason=None
            except (ValueError,RuntimeError) as exc:
                accepted=False;latent_finite=None;reason=str(exc)
            observations.append({'raw_prediction':diagnostic,'interface_accepted':accepted,
                'latent_finite':latent_finite,'error':reason})
        entry={'checkpoint':str(checkpoint),'step':policy.saved['step'],'observations':observations,
            'maximum_first_displacement_native':max(x['raw_prediction']['max_first_displacement_native'] for x in observations),
            'maximum_raw_domain_overshoot_native':max(x['raw_prediction']['worst_domain_overshoot'] for x in observations),
            'interface_rejected_samples':sum(not x['interface_accepted'] for x in observations)}
        provenance=policy.saved.get('config',{}).get('unlabelled_feasibility_calibration') or []
        entry['scene_used_for_unlabelled_domain_calibration']=any(
            Path(item['scene']).resolve()==args.scene.resolve() for item in provenance)
        entry['independent_task_success_evaluation']=False
        result.append(entry)
        print(json.dumps({k:v for k,v in entry.items() if k!='observations'}),flush=True)
        del policy
    with args.output.open('x') as out:
        json.dump({'scope':'Saved-start observation diagnostic without action labels',
            'scene':str(args.scene),'checkpoints':result,'real_world_success':'NOT EVALUATED',
            'robot_commands_sent':False,'warning':'Small displacement is not proof of correct motion. No automatic deployment.'},out,indent=2)


if __name__=='__main__':main()
