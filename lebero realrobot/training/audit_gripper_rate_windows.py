"""Localize recorded-command errors without changing action labels or robot state."""
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools
from train_tape_isolated_gripper import encode
from audit_tape_alignment_phases import recording_audit


def main():
    root=Path(__file__).resolve().parent
    output=root/'tape_gripper_rate_windows_20260921_v1'
    output.mkdir(exist_ok=False)
    config=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve=lambda x:(root/x).resolve()
    torch.set_num_threads(2)
    parent_path=resolve(config['parent'])
    candidate_path=root/'tape_balanced_convergence_20260921_v1/best_research_NOT_DEPLOYABLE.pt'
    parent=TimestampedTapeInference(parent_path,device='cuda').model.eval().requires_grad_(False)
    candidate=TimestampedTapeInference(candidate_path,device='cuda').model.eval().requires_grad_(False)
    data=SpatialData(resolve(config['cache']),resolve(config['spatial']))
    temporal=TemporalData(data,resolve(config['data_root']));pools=make_pools(data,temporal)
    cached={}; summaries={};worst=[]
    for split,names in [('train',['recorded','train_6_10','train_8_6','train_drop']),
                        ('dev',['nominal','recorded','dev_6p5_9','dev_9_7p5_drop'])]:
        cached[split]={}
        for name in names:
            pairs=pools[name][split]
            c=encode(parent,candidate,data,temporal,pairs,name)
            c.pop('features')
            c={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in c.items()}
            c['pairs']=pairs;cached[split][name]=c
            e0=(c['baseline'][...,[5,11]]-c['target'][...,[5,11]]).abs()*50
            e1=(c['candidate'][...,[5,11]]-c['target'][...,[5,11]]).abs()*50
            groups={}
            for i,ep in enumerate(data.episodes):
                for ph in sorted(set(c['phase_names'])):
                    mask=(c['episode']==i)&torch.tensor([x==ph for x in c['phase_names']])
                    if mask.any():
                        groups[f'{ep["recording"]}/{ph}']=dict(windows=int(mask.sum()),
                            parent_mae=float(e0[mask].mean()),candidate_mae=float(e1[mask].mean()),
                            delta_by_horizon_and_gripper=(e1[mask]-e0[mask]).mean(0).tolist())
            summaries[split+'/'+name]=groups
            if split=='dev' and name!='nominal':
                delta=(e1-e0).mean((1,2))
                for idx in torch.argsort(delta,descending=True)[:12].tolist():
                    ei,j=pairs[idx];ep=data.episodes[ei];row=temporal.rows[ei][j];plan=temporal.plans[name][(ei,j)]
                    cameras={}
                    for k,role in enumerate(('global','wrist')):
                        src=ep['mapping'][role];image_row=temporal.rows[ei][plan['camera'][k][-1]]
                        info=image_row['camera'][src]
                        cameras[role]=dict(source_row=plan['camera'][k][-1],
                            age_ms=1000*(row['sampled_monotonic']-info['captured_monotonic']),image=image_row['images'][src])
                    worst.append(dict(profile=name,episode=ep['recording'],frame=j,time=row['t'],phase=c['phase_names'][idx],
                        delta_mae=float(delta[idx]),parent_mae=float(e0[idx].mean()),candidate_mae=float(e1[idx].mean()),
                        horizon_joint_delta=(e1[idx]-e0[idx]).tolist(),cameras=cameras,
                        history_latest_state=plan['state'][-1],future_input_leak=any(x>j for ids in plan['camera'] for x in ids)))
            print('CACHED',split,name,len(pairs),flush=True)
    torch.save(dict(cache=cached,parent=str(parent_path),candidate=str(candidate_path),
        scope='Within-demo development; no independent test evaluation',execution_authorized=False),output/'frozen_proposals.pt')
    report=dict(groups=summaries,worst_development_windows=worst,
        recording_audits=[recording_audit(ep,rows) for ep,rows in zip(data.episodes,temporal.rows)],
        labels_shifted=False,robot_commands_sent=False,test_evaluated=False)
    (output/'audit.json').write_text(json.dumps(report,indent=2))
    for name,groups in summaries.items():
        bad=sorted([(k,v['candidate_mae']-v['parent_mae'],v['windows']) for k,v in groups.items()],key=lambda x:-x[1])[:4]
        print(name,json.dumps(bad),flush=True)
    print('WORST',json.dumps(sorted(worst,key=lambda x:-x['delta_mae'])[:3]),flush=True)


if __name__=='__main__':main()
