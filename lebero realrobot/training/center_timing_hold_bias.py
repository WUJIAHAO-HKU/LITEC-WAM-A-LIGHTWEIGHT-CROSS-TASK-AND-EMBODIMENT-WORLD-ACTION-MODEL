"""Train-only analytic centering of a timing-adapter update on command-hold windows.

The hidden layer and shared model are frozen. Center only the final-layer bias so
the average gated context UPDATE on training hold inputs is zero. This is neither
a motor hold command nor an output clamp. No labels are shifted, no robot I/O.
"""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from repair_tape_transition_timing import evaluate,score,checks
from audit_tape_alignment_phases import command_phase
from cache_timestamped_shadow import tensor_digest
from train_distinct_future_feedback import native_scale


def centered_bias(parent_weight,parent_bias,candidate_weight,hidden_sum,gate_sum):
    if not torch.isfinite(gate_sum) or float(gate_sum)<=0:raise ValueError('Positive gate mass required')
    centroid=hidden_sum/gate_sum
    return parent_bias-(candidate_weight-parent_weight)@centroid


def report_checks(metrics,original,candidate):
    result=checks(metrics,original)
    result['gripper_gain_retained']=all(m['gripper_mae']<=candidate[n]['gripper_mae']+1e-5 for n,m in metrics.items())
    result['right_wrist_restored']=all(m['first_joint_mae'][9]<=original[n]['first_joint_mae'][9]+1e-5 for n,m in metrics.items())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','candidate','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--bias-steps',type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    parent=TimestampedTapeInference(a.parent,device='cuda').model.eval().requires_grad_(False)
    model=TimestampedTapeInference(a.candidate,device='cuda').model.eval().requires_grad_(False)
    unchanged=lambda m:{k:v for k,v in m.state_dict().items() if not k.startswith('adapter.2.')}
    if tensor_digest(unchanged(parent))!=tensor_digest(unchanged(model)):raise ValueError('Not a last-layer-only candidate')
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    profiles=['recorded','train_6_10','train_8_6','train_drop'];audits=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    original=evaluate(parent,data,temporal,pools,audits);candidate=evaluate(model,data,temporal,pools,audits)
    hidden_sum=torch.zeros(model.adapter[0].out_features,device='cuda',dtype=torch.float64)
    gate_sum=torch.zeros((),device='cuda',dtype=torch.float64);counts={}
    with torch.no_grad():
        for name in profiles:
            pairs=[pair for pair in pools[name]['train'] if command_phase(temporal.rows[pair[0]],pair[1])=='holding']
            counts[name]=len(pairs)
            for start in range(0,len(pairs),64):
                v,s,t,_,_,_,sp,dt=get_batch(data,temporal,pairs[start:start+64],name)
                x=torch.cat((v.flatten(2),s,dt),-1)
                hidden=model.adapter[1](model.adapter[0](x))
                gate=dt[...,[0,1,3,4,6]].amax(-1,keepdim=True).clamp(0,1)
                hidden_sum+=(hidden.double()*gate.double()).sum((0,1));gate_sum+=gate.double().sum()
        old=model.adapter[-1].bias.clone()
        new=centered_bias(parent.adapter[-1].weight.double(),parent.adapter[-1].bias.double(),
            model.adapter[-1].weight.double(),hidden_sum,gate_sum).to(old)
        model.adapter[-1].bias.copy_(new)
    analytic=evaluate(model,data,temporal,pools,audits)
    (a.output/'analytic_audit.json').write_text(json.dumps(dict(metrics=analytic,checks=report_checks(analytic,original,candidate)),indent=2))
    selected_step=0
    if a.bias_steps:
        anchor=TimestampedTapeInference(a.candidate,device='cuda').model.eval().requires_grad_(False)
        with torch.no_grad():model.adapter[-1].bias.copy_(old)
        model.adapter[-1].bias.requires_grad_(True)
        opt=torch.optim.Adam([model.adapter[-1].bias],lr=1e-6)
        rng=np.random.default_rng(981)
        holds={n:[x for x in pools[n]['train'] if command_phase(temporal.rows[x[0]],x[1])=='holding'] for n in profiles}
        other=[j for j in range(12) if j!=9];best_score=float('inf');best_bias=None
        for step in range(1,a.bias_steps+1):
            name=profiles[(step-1)%len(profiles)];pool=pools[name]['train']
            pairs=[pool[i] for i in rng.integers(len(pool),size=32)]
            if holds[name]:pairs[:16]=[holds[name][i] for i in rng.integers(len(holds[name]),size=16)]
            v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,pairs,name)
            hold=torch.tensor([command_phase(temporal.rows[i],j)=='holding' for i,j in pairs],device='cuda')
            with torch.no_grad():
                original_pred=parent(v,s,t,sp,dt)[0];candidate_pred=anchor(v,s,t,sp,dt)[0]
                # Preserve the original wrist proposal on holds; preserve the candidate on moves.
                wrist_teacher=torch.where(hold[:,None],original_pred[:,:,9],candidate_pred[:,:,9])
            pred=model(v,s,t,sp,dt)[0];scale=native_scale(pred)
            delta=(pred-candidate_pred)*scale
            preserve=F.smooth_l1_loss(delta[:,:,other],torch.zeros_like(delta[:,:,other]),beta=.05)
            grip=F.smooth_l1_loss(delta[:,:,[5,11]],torch.zeros_like(delta[:,:,[5,11]]),beta=.05)
            wrist=(pred[:,:,9]-wrist_teacher)*100
            wrist_loss=F.smooth_l1_loss(wrist,torch.zeros_like(wrist),beta=.05)
            domain=(torch.relu(pred.abs()-1)*scale).square().amax((1,2)).mean()
            loss=10*preserve+20*grip+5*wrist_loss+domain
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite bias loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([model.adapter[-1].bias],1.);opt.step()
            if step%100==0 or step==a.bias_steps:
                m=evaluate(model,data,temporal,pools,audits);flags=report_checks(m,original,candidate)
                row=dict(step=step,loss=float(loss),score=score(m),checks=flags,metrics=m)
                with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
                if all(flags.values()) and score(m)<best_score:
                    best_score=score(m);best_bias=model.adapter[-1].bias.detach().clone();selected_step=step
        if best_bias is not None:
            with torch.no_grad():model.adapter[-1].bias.copy_(best_bias)
        else:selected_step=a.bias_steps
        new=model.adapter[-1].bias.detach().clone()
    after=evaluate(model,data,temporal,pools,audits)
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v,before[k])]
    if set(changed)-{'adapter.2.bias'}:raise RuntimeError('Unexpected parameter change')
    flags=report_checks(after,original,candidate)
    pack=torch.load(a.candidate,map_location='cpu',weights_only=False)
    pack.update(adapter=model.adapter.state_dict(),execution_authorized=False,fresh_validation_required=True,
        hold_bias_centering_parent=str(a.parent),hold_bias_centering_source=str(a.candidate),training_hold_counts=counts,
        bias_optimization_steps=a.bias_steps,selected_bias_step=selected_step)
    torch.save(pack,a.output/'candidate_NOT_DEPLOYABLE.pt')
    result=dict(original=original,before=candidate,after=after,checks=flags,accepted=all(flags.values()),
        training_hold_counts=counts,gate_mass=float(gate_sum),changed_parameters=changed,
        max_bias_change=float((new-old).abs().max()),scores=dict(original=score(original),before=score(candidate),after=score(after)),
        bias_optimization_steps=a.bias_steps,selected_bias_step=selected_step,
        scope=('Training-only bias fitting with frozen teacher proposals' if a.bias_steps else 'Training-only analytic centering')
            +'; development screening, NOT real success. Hold is a command-motion proxy.',
        execution_authorized=False,test_evaluated=False,robot_commands_sent=False)
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('original','before','after')}),flush=True)


if __name__=='__main__':main()
