"""Predefined same-weight feedback variants on unchanged purged dev windows."""
import json,time
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from command_future_refeedback import action_from_forecast,refine_proposal
from cache_timestamped_shadow import tensor_digest


def metrics(pred,target):
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50]);e=(pred-target).abs()*scale
    return dict(first_mae=float(e[:,0].mean()),chunk_mae=float(e.mean()),gripper_mae=float(e[...,[5,11]].mean()),
        right_wrist_first=float(e[:,0,9].mean()),right_wrist_tail=float(e[:,1:,9].mean()),
        first_joint_mae=e[:,0].mean(0).tolist(),horizon_mae=e.mean((0,2)).tolist(),
        violating_chunks=int(((pred.abs()>1+1e-7).any((1,2))).sum()),
        max_overshoot=float(((pred.abs()-1).clamp_min(0)*scale).max()))


def main():
    root=Path(__file__).resolve().parent;outdir=root/'command_refeedback_20260921_v1';outdir.mkdir(exist_ok=False)
    cfg=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments'];resolve=lambda x:(root/x).resolve()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.6)
    policy=TimestampedTapeInference(resolve(cfg['parent']),device='cuda').model.eval().requires_grad_(False)
    before=tensor_digest(policy.state_dict())
    data=SpatialData(resolve(cfg['cache']),resolve(cfg['spatial']));temporal=TemporalData(data,resolve(cfg['data_root']));pools=make_pools(data,temporal)
    names=['baseline','seed_identity','refeed_full','refeed_gain025','oracle_recorded_command_NOT_DEPLOYABLE']
    profiles={};identity=0.;zero_identity=0.;latency_inputs=None
    with torch.inference_mode():
        for profile in ('nominal','recorded','dev_6p5_9','dev_9_7p5_drop'):
            pairs=pools[profile]['dev'];preds={n:[] for n in names};targets=[];epi=[];shifts=[]
            for start in range(0,len(pairs),32):
                ids=pairs[start:start+32];v,s,t,a,_,_,sp,dt=get_batch(data,temporal,ids,profile)
                initial,out=policy(v,s,t,sp,dt)
                seed_world=policy.base.world(v,s,t,out['seed'],out['context'])
                candidate_world=policy.base.world(v,s,t,initial,out['context'])
                recorded_world=policy.base.world(v,s,t,a,out['context'])
                values=dict(baseline=initial,seed_identity=action_from_forecast(policy,v,out,seed_world),
                    refeed_full=action_from_forecast(policy,v,out,candidate_world),
                    refeed_gain025=action_from_forecast(policy,v,out,candidate_world,.25),
                    oracle_recorded_command_NOT_DEPLOYABLE=action_from_forecast(policy,v,out,recorded_world))
                identity=max(identity,float((values['seed_identity']-initial).abs().max()))
                zero_identity=max(zero_identity,float((action_from_forecast(policy,v,out,candidate_world,0)-initial).abs().max()))
                for n,p in values.items():preds[n].append(p.cpu())
                targets.append(a.cpu());epi.extend(i for i,j in ids)
                if profile=='recorded' and latency_inputs is None:
                    latency_inputs=tuple(x[:1].clone() for x in (v,s,t,sp,dt))
                    torch.save(dict(inputs=[x.cpu() for x in latency_inputs],baseline=initial[:1].cpu(),
                        parent=str(resolve(cfg['parent'])),parent_digest=before,profile=profile,pair=ids[0],
                        scope='Frozen visual features from actual recording; no sensor/USB timing'),outdir/'latency_input.pt')
            target=torch.cat(targets);ep=torch.tensor(epi);preds={n:torch.cat(v) for n,v in preds.items()}
            baseline=metrics(preds['baseline'],target);r={}
            for n,p in preds.items():
                m=metrics(p,target);m['episode']={str(i):metrics(p[ep==i],target[ep==i]) for i in ep.unique().tolist()}
                scale=p.new_tensor([100]*5+[50]+[100]*5+[50])
                m['change_vs_baseline_max_native']=float(((p-preds['baseline']).abs()*scale).max())
                m['change_vs_baseline_mean_native']=float(((p-preds['baseline']).abs()*scale).mean())
                r[n]=m
            profiles[profile]=dict(windows=len(pairs),variants=r)
            print(profile,json.dumps({n:{k:r[n][k] for k in ('first_mae','chunk_mae','right_wrist_tail','violating_chunks','change_vs_baseline_max_native')} for n in names}),flush=True)
    if identity>1e-7 or zero_identity>1e-7:raise RuntimeError('Identity feedback must exactly reproduce baseline')
    report=dict(profiles=profiles,same_weights_unchanged=before==tensor_digest(policy.state_dict()),
        seed_identity_max_normalized_error=identity,zero_gain_max_normalized_error=zero_identity,
        candidate_gains_prespecified=[1.,.25],no_training=True,test_evaluated=False,robot_commands_sent=False,execution_authorized=False,
        scope='Same weights and same per-profile purged development windows from reused demos. Not independent generalization, not closed-loop success.',
        oracle_scope='Recorded future commands are known offline only. Oracle row cannot be deployed or counted as autonomous performance.',
        consistency_note='Refinement changes the proposal used to predict its feedback future. Optional paired recomputation describes final action; no fixed-point convergence claim.')
    (outdir/'effect_audit.json').write_text(json.dumps(report,indent=2))
    print('DONE',flush=True)

if __name__=='__main__':main()
