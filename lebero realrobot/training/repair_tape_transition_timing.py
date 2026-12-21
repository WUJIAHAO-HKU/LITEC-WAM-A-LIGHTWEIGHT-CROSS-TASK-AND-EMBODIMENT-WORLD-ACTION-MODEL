"""Offline causal-input transition repair, only the existing timing adapter's last layer.

No world-feedback architecture changes, no shifted labels, no hardware actions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from train_distinct_future_feedback import native_scale,measure
from audit_tape_alignment_phases import command_phase
from cache_timestamped_shadow import tensor_digest


@torch.no_grad()
def evaluate(model,data,temporal,pools,profiles):
    result={}
    for profile in profiles:
        chunks=[];targets=[];phases=[]
        for start in range(0,len(pools[profile]['dev']),32):
            pairs=pools[profile]['dev'][start:start+32];v,s,t,a,_,_,sp,dt=get_batch(data,temporal,pairs,profile)
            chunks.append(model(v,s,t,sp,dt)[0]);targets.append(a)
            phases.extend(command_phase(temporal.rows[i],j) for i,j in pairs)
        pred=torch.cat(chunks);target=torch.cat(targets);m=measure(pred,{'target':target})
        m['phase']={}
        for phase in sorted(set(phases)):
            mask=torch.tensor([x==phase for x in phases],device=pred.device)
            m['phase'][phase]=measure(pred[mask],{'target':target[mask]})
        result[profile]=m
    return result


def score(metrics):return float(np.mean([m['score'] for m in metrics.values()]))


def checks(metrics,baseline):
    groups=all(all(m[k]<=baseline[n][k]+1e-5 for k in ('action_mae','first_mae','gripper_mae'))
        and m['max_overshoot']<=baseline[n]['max_overshoot']+.01
        and m['violating_chunks']<=baseline[n]['violating_chunks'] for n,m in metrics.items())
    phases=all(m['phase'][phase]['first_mae']<=baseline[n]['phase'][phase]['first_mae']+1e-5
        for n,m in metrics.items() for phase in ('arm_moving','holding') if phase in m['phase'])
    joints=all(all(x<=y+1e-5 for x,y in zip(m['first_joint_mae'],baseline[n]['first_joint_mae'])) for n,m in metrics.items())
    return dict(group_nonregression=groups,moving_and_holding_nonregression=phases,joint_nonregression=joints)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','cache','spatial','data-root','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=800);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval-every',type=int,default=100);p.add_argument('--lr',type=float,default=2e-6)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(971);rng=np.random.default_rng(971)
    torch.cuda.set_per_process_memory_fraction(.35)
    parent_pack=torch.load(a.parent,map_location='cpu',weights_only=False)
    model=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    reference=TimestampedTapeInference(a.parent,device='cuda').model.eval().requires_grad_(False)
    model.requires_grad_(False);model.adapter[-1].requires_grad_(True)
    fixed_before=tensor_digest({k:v for k,v in model.state_dict().items() if not k.startswith('adapter.2.')})
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    profiles=['recorded','train_6_10','train_8_6','train_drop'];audits=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    baseline=evaluate(model,data,temporal,pools,audits)
    moving={n:[pair for pair in pools[n]['train'] if command_phase(temporal.rows[pair[0]],pair[1])!='holding'] for n in profiles}
    scope=dict(parent=str(a.parent),steps=a.steps,batch=a.batch,lr=a.lr,labels_shifted=False,
        trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        trainable_components='existing timing adapter output linear layer only',baseline_dev=baseline,
        sampling='Half uniform causal training windows; half command-transition/moving training windows',
        scope='Purged within-demo development blocks; parent fitted all four demos, not unseen episodes or real success',
        robot_commands_sent=False,test_evaluated=False,execution_authorized=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2));print('SETUP '+json.dumps(dict(baseline_score=score(baseline),trainable_parameters=scope['trainable_parameters'])),flush=True)
    opt=torch.optim.AdamW(model.adapter[-1].parameters(),lr=a.lr,weight_decay=0.)
    best_score=score(baseline);best_step=None
    def save(path,step,metrics):
        pack={k:v for k,v in parent_pack.items() if k!='optimizer'}
        pack.update(adapter=model.adapter.state_dict(),step=step,source_parent=str(a.parent),
            execution_authorized=False,fresh_validation_required=True,training_scope=scope['scope'],dev_metrics=metrics)
        torch.save(pack,path)
    for step in range(1,a.steps+1):
        name=profiles[(step-1)%len(profiles)];pool=pools[name]['train']
        pairs=[pool[i] for i in rng.integers(len(pool),size=a.batch)]
        if moving[name]:pairs[:a.batch//2]=[moving[name][i] for i in rng.integers(len(moving[name]),size=a.batch//2)]
        v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,pairs,name)
        with torch.no_grad():original=reference(v,s,t,sp,dt)[0]
        pred=model(v,s,t,sp,dt)[0];scale=native_scale(pred)
        err=(pred-actions).abs()*scale;referr=(original-actions).abs()*scale
        action=err.mean()+2*err[:,0].mean()+err[...,[5,11]].mean()
        protect=torch.relu(err[:,0].mean(0)-referr[:,0].mean(0)).mean()
        consistency=((pred-original)*scale).square().mean()
        domain=(torch.relu(pred.abs()-1)*scale).square().amax((1,2)).mean()
        loss=action+3*protect+.2*consistency+domain
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.adapter[-1].parameters(),1.);opt.step()
        if step%a.eval_every==0 or step==a.steps:
            metrics=evaluate(model,data,temporal,pools,audits);flags=checks(metrics,baseline);current=score(metrics)
            row=dict(step=step,score=current,checks=flags,train_loss=float(loss),metrics=metrics)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
            save(a.output/'last_NOT_DEPLOYABLE.pt',step,metrics)
            if all(flags.values()) and current<best_score:
                best_score=current;best_step=step;save(a.output/'best_NOT_DEPLOYABLE.pt',step,metrics)
    if fixed_before!=tensor_digest({k:v for k,v in model.state_dict().items() if not k.startswith('adapter.2.')}):raise RuntimeError('Frozen components changed')
    chosen=a.output/('best_NOT_DEPLOYABLE.pt' if best_step is not None else 'last_NOT_DEPLOYABLE.pt')
    chosen_pack=torch.load(chosen,map_location='cuda',weights_only=False);model.adapter.load_state_dict(chosen_pack['adapter'])
    final=evaluate(model,data,temporal,pools,audits)
    result=dict(selected_checkpoint=str(chosen),step=chosen_pack['step'],accepted=best_step is not None,
        checks=checks(final,baseline),dev_metrics=final,base_and_other_layers_unchanged=True,
        execution_authorized=False,labels_shifted=False,test_evaluated=False)
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2));print('COMPLETE '+json.dumps({k:v for k,v in result.items() if k!='dev_metrics'}),flush=True)


if __name__=='__main__':main()
