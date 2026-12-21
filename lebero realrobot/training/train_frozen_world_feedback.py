"""Offline stage-two experiment; freeze spatial dynamics and fit only world feedback.

No held-out test is repeatedly queried: selection/ablations use development blocks.
The parent already saw the four demonstrations. This is not a generalization claim.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from spatial_future_feedback import LocalVelocityFutureFeedback,ActionResidualFutureFeedback
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch,evaluate,phase_mask
from cache_timestamped_shadow import tensor_digest


def frozen_state(model):
    return {k:v for k,v in model.state_dict().items() if not k.startswith('spatial_feedback.')}


def score(metrics):
    return float(np.mean([m['action_mae']+.5*m['first_mae']+m['gripper_mae'] for m in metrics.values()]))


def guards(metrics,baseline):
    return all(
        all(m[k]<=baseline[name][k]+1e-5 for k in ('action_mae','first_mae','gripper_mae'))
        and m['max_domain_overshoot_native']<=baseline[name]['max_domain_overshoot_native']+.01
        and m['violating_chunks']<=baseline[name]['violating_chunks']
        and m['world_mse_paired']<m['world_mse_persistence']
        for name,m in metrics.items())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','world','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--feedback-space',choices=('condition','action'),default='condition')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(932);rng=np.random.default_rng(932)
    torch.cuda.set_per_process_memory_fraction(.35)
    parent=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    parent_digest=tensor_digest(parent.state_dict())
    pack=torch.load(a.world,map_location='cuda',weights_only=False)
    if pack['parent_digest']!=parent_digest or pack['architecture']!='local_velocity':raise ValueError('World/parent mismatch')
    cls=ActionResidualFutureFeedback if a.feedback_space=='action' else LocalVelocityFutureFeedback
    model=cls(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).cuda().eval()
    if set(model.adapter_state())!=set(pack['adapter']):raise ValueError('World schema mismatch')
    initial={k:v for k,v in pack['adapter'].items() if a.feedback_space!='action' or not k.startswith('spatial_feedback.')}
    model.load_state_dict(initial,strict=False)
    model.freeze_world_train_feedback()
    fixed_digest=tensor_digest(frozen_state(model))
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    audits=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    baseline={n:evaluate(model,data,temporal,pools[n]['dev'],n,'off') for n in audits}
    scope=dict(parent=str(a.parent),source_world=str(a.world),parent_digest=parent_digest,
        frozen_state_digest=fixed_digest,trainable_parameters=count,steps=a.steps,batch=a.batch,lr=a.lr,
        feedback_space=a.feedback_space,
        selection='Development only; every profile action/first/gripper MAE must not regress; no extra violating chunks',
        scope='Four parent-fitted demonstrations; temporally purged development blocks for new branch, not independent generalization',
        test_evaluated=False,execution_authorized=False,baseline_dev=baseline)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2))
    print('SETUP '+json.dumps(dict(trainable_parameters=count,baseline_score=score(baseline))),flush=True)
    # Zero-timing nominal path is structurally unchanged and supplies no gradient.
    profiles=['recorded','train_6_10','train_8_6','train_drop']
    phase_pools={}
    for name in profiles:
        phase_pools[name]=[]
        for pair in pools[name]['train']:
            i,j=pair;e=data.episodes[i]
            if bool(phase_mask(e['state'][j:j+1][None],e['action'][j:j+data.h][None])[0]):phase_pools[name].append(pair)
    opt=torch.optim.AdamW(model.spatial_feedback.parameters(),lr=a.lr,weight_decay=1e-5)
    best_score=score(baseline);best_step=None
    def save(name,step,metrics):
        torch.save(dict(schema='spatial_future_feedback_v1_NOT_DEPLOYABLE',parent=str(a.parent),parent_digest=parent_digest,
            architecture='action_residual' if a.feedback_space=='action' else 'local_velocity',channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank'],
            adapter=model.adapter_state(),step=step,metrics=metrics,execution_authorized=False,
            training_stage='frozen_world_feedback',source_world=str(a.world)),a.output/name)
    for step in range(1,a.steps+1):
        name=profiles[(step-1)%len(profiles)];pool=pools[name]['train']
        pairs=[pool[i] for i in rng.integers(len(pool),size=a.batch)]
        phase=phase_pools[name]
        if phase:pairs[:a.batch//2]=[phase[i] for i in rng.integers(len(phase),size=a.batch//2)]
        v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,pairs,name)
        pred,out=model(v,s,t,sp,dt)
        scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
        err=(pred-actions).abs()*scale
        # Match the selection metric instead of minimizing a different Huber objective.
        action=err.mean()+.5*err[:,0].mean()+err[...,[5,11]].mean()
        domain=(torch.relu(pred.abs()-1)*scale).square().amax((1,2)).mean()
        preserve=((pred-out['baseline'])*scale).square().mean()
        loss=action+domain+.1*preserve
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.spatial_feedback.parameters(),1.);opt.step()
        if step%a.eval_every==0 or step==a.steps:
            metrics={n:evaluate(model,data,temporal,pools[n]['dev'],n) for n in audits}
            current=score(metrics);acceptable=guards(metrics,baseline)
            row=dict(step=step,action_loss=float(action),domain_loss=float(domain),preservation_loss=float(preserve),
                selection_score=current,guard_passed=acceptable,metrics=metrics)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps({k:val for k,val in row.items() if k!='metrics'}),flush=True)
            save('last_NOT_DEPLOYABLE.pt',step,metrics)
            if acceptable and current<best_score:
                best_score=current;best_step=step;save('best_NOT_DEPLOYABLE.pt',step,metrics)
    chosen=a.output/('best_NOT_DEPLOYABLE.pt' if best_step is not None else 'last_NOT_DEPLOYABLE.pt')
    result_pack=torch.load(chosen,map_location='cuda',weights_only=False)
    model.load_state_dict(result_pack['adapter'],strict=False)
    ablations={n:{mode:evaluate(model,data,temporal,pools[n]['dev'],n,mode) for mode in ('off','on','zero','shuffled')} for n in audits}
    if tensor_digest(frozen_state(model))!=fixed_digest:raise RuntimeError('Frozen world/parent changed')
    if any(m['zero']['max_action_change_from_parent_native']>1e-4 for m in ablations.values()):raise RuntimeError('Zero feedback parity failed')
    result=dict(selected_checkpoint=str(chosen),selected_step=result_pack['step'],development_guard_passed=best_step is not None,
        frozen_world_and_parent_unchanged=True,trainable_parameters=count,development_ablations=ablations,
        test_evaluated=False,execution_authorized=False,scope=scope['scope'])
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE '+json.dumps({k:v for k,v in result.items() if k!='development_ablations'}),flush=True)


if __name__=='__main__':main()
