"""Offline future-specific feedback experiment; no hardware or test-set selection.

Cache frozen forecasts, remove their common direction, and regress differences in
recorded action corrections. Mismatched controls are evaluation-only: never train
a wrong-future policy to fail just to manufacture an ablation gap.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_temporal import TimestampedTapeInference
from spatial_future_feedback import ActionResidualFutureFeedback,DistinctFutureFeedback,ContextualFutureFeedback,SceneContextFutureFeedback
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from cache_timestamped_shadow import tensor_digest


def frozen_digest(model):
    return tensor_digest({k:v for k,v in model.state_dict().items() if not k.startswith('spatial_feedback.')})


@torch.no_grad()
def encode(model,data,temporal,pairs,profile):
    result={k:[] for k in ('descriptor','baseline','target','gate','episode','anchor','observation')}
    for start in range(0,len(pairs),32):
        selected=pairs[start:start+32]
        v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,selected,profile)
        baseline,out=model(v,s,t,sp,dt,feedback='off')
        descriptor=model.descriptor(out['spatial_future']-out['current_tokens'][:,None])
        gate=dt[...,[0,1,3,4,6]].amax((1,2)).clamp(0,1)*(t==1).to(baseline)
        values=dict(descriptor=descriptor,baseline=baseline,target=actions,gate=gate,
            observation=SceneContextFutureFeedback.scene_observation(out['current_tokens'],s),
            episode=torch.tensor([i for i,j in selected],device=v.device),
            anchor=torch.tensor([j for i,j in selected],device=v.device))
        for k,val in values.items():result[k].append(val.detach())
    return {k:torch.cat(v) for k,v in result.items()}


def native_scale(x):return x.new_tensor([100]*5+[50]+[100]*5+[50])


def apply_feedback(model,c,descriptor):
    extra={'observation':c['observation']} if getattr(model,'needs_scene_context',False) else {}
    return model.actions_from_descriptor(c['baseline'],descriptor,c['gate'],**extra)


def error_vector(pred,target):
    err=(pred-target).abs()*native_scale(pred)
    return err.mean((1,2))+.5*err[:,0].mean(1)+err[...,[5,11]].mean((1,2))


def protected_action_loss(pred,target,baseline,first_weight=.5,protection_weight=0.):
    """Train-only penalty for per-joint regressions, including the executed first step."""
    err=(pred-target).abs()*native_scale(pred)
    reference=(baseline.detach()-target).abs()*native_scale(pred)
    first_excess=torch.relu(err[:,0].mean(0)-reference[:,0].mean(0))
    chunk_excess=torch.relu(err.mean((0,1))-reference.mean((0,1)))
    protection=first_excess.mean()+chunk_excess.mean()
    action=err.mean()+first_weight*err[:,0].mean()+err[...,[5,11]].mean()
    return action+protection_weight*protection,protection


def measure(pred,c):
    err=(pred-c['target']).abs()*native_scale(pred)
    over=(torch.relu(pred.abs()-1)*native_scale(pred)).amax((1,2))
    return dict(action_mae=float(err.mean()),first_mae=float(err[:,0].mean()),
        gripper_mae=float(err[...,[5,11]].mean()),score=float(error_vector(pred,c['target']).mean()),
        max_overshoot=float(over.max()),violating_chunks=int((over>0).sum()),windows=len(pred),
        first_joint_mae=err[:,0].mean(0).tolist(),chunk_joint_mae=err.mean((0,1)).tolist(),
        horizon_mae=err.mean((0,2)).tolist())


def cross_episode_donors(c,seed):
    rng=np.random.default_rng(seed);ids=c['episode'].cpu().numpy();result=[]
    for episode in ids:
        eligible=np.flatnonzero(ids!=episode)
        if not len(eligible):raise ValueError('Cross-episode control requires multiple episodes')
        result.append(int(rng.choice(eligible)))
    return torch.tensor(result,device=c['descriptor'].device)


@torch.no_grad()
def audit(model,c,mean_descriptor):
    def prediction(d):return apply_feedback(model,c,d)
    on=prediction(c['descriptor']);zero=prediction(torch.zeros_like(c['descriptor']))
    if not torch.equal(zero,c['baseline']):raise RuntimeError('Zero feedback parity failed')
    mean=prediction(mean_descriptor.expand_as(c['descriptor']))
    result=dict(off=measure(c['baseline'],c),on=measure(on,c),mean_future=measure(mean,c),cross_episode=[])
    for seed in range(945,950):
        donors=cross_episode_donors(c,seed)
        result['cross_episode'].append(measure(prediction(c['descriptor'][donors]),c))
    change=(on-c['baseline'])*native_scale(on)
    result['residual_mean_energy_fraction']=float(change.mean(0).square().mean()/change.square().mean().clamp_min(1e-12))
    result['per_episode']={}
    for i in c['episode'].unique():
        mask=c['episode']==i;sub={k:v[mask] for k,v in c.items()}
        result['per_episode'][str(int(i))]=dict(off=measure(sub['baseline'],sub),on=measure(on[mask],sub))
    return result


def aggregate(audits,mode='on'):
    return float(np.mean([m[mode]['score'] for m in audits.values()]))


def selection(audits,previous_score,protect_joints=False):
    nonregression=all(all(m['on'][key]<=m['off'][key]+1e-5 for key in ('action_mae','first_mae','gripper_mae'))
        and m['on']['max_overshoot']<=m['off']['max_overshoot']+.01
        and m['on']['violating_chunks']<=m['off']['violating_chunks'] for m in audits.values())
    active=[m for name,m in audits.items() if name!='nominal']
    # An engineering screen, NOT a significance test or a physical causal claim.
    future_specific=all(m['on']['score']+.0005 < m['mean_future']['score']
        and m['on']['score']+.0005 < min(x['score'] for x in m['cross_episode']) for m in active)
    checks=dict(nonregression=nonregression,future_specific=future_specific,
        beats_previous=aggregate(audits)<previous_score)
    if protect_joints:
        checks['joint_nonregression']=all(all(x<=y+1e-5 for x,y in zip(m['on'][key],m['off'][key]))
            for m in audits.values() for key in ('first_joint_mae','chunk_joint_mae'))
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','previous','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=200);p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--first-weight',type=float,default=.5)
    p.add_argument('--joint-protection-weight',type=float,default=0.)
    p.add_argument('--contextual',action='store_true')
    p.add_argument('--scene-context',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(943);torch.cuda.set_per_process_memory_fraction(.35)
    parent=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    pack=torch.load(a.previous,map_location='cuda',weights_only=False)
    parent_digest=tensor_digest(parent.state_dict())
    if pack['parent_digest']!=parent_digest or pack['architecture']!='action_residual':raise ValueError('Unexpected previous model')
    old=ActionResidualFutureFeedback(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).cuda().eval()
    if set(old.adapter_state())!=set(pack['adapter']):raise ValueError('Checkpoint mismatch')
    old.load_state_dict(pack['adapter'],strict=False);old.requires_grad_(False)
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    profiles=['recorded','train_6_10','train_8_6','train_drop'];audit_profiles=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    train={n:encode(old,data,temporal,pools[n]['train'],n) for n in profiles}
    dev={n:encode(old,data,temporal,pools[n]['dev'],n) for n in audit_profiles}
    all_descriptors=torch.cat([c['descriptor'] for c in train.values()]);mean=all_descriptors.mean(0,keepdim=True)
    old_audits={n:audit(old,c,mean) for n,c in dev.items()}
    (a.output/'previous_audit.json').write_text(json.dumps(old_audits,indent=2))
    previous_score=aggregate(old_audits)
    common_energy=float(mean.square().sum()/all_descriptors.square().sum(1).mean())
    print('BASELINE '+json.dumps(dict(previous_score=previous_score,descriptor_common_energy_fraction=common_energy,
        previous_control_check=selection(old_audits,previous_score))),flush=True)
    results=[]
    # Equal initialization and minibatches: isolate the pair-difference loss.
    for pair_weight in (0.,.5):
        torch.manual_seed(944);rng=np.random.default_rng(944)
        cls=SceneContextFutureFeedback if a.scene_context else (ContextualFutureFeedback if a.contextual else DistinctFutureFeedback)
        model=cls(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).cuda().eval()
        model.load_state_dict({k:v for k,v in pack['adapter'].items() if not k.startswith('spatial_feedback.')},strict=False)
        model.fit_descriptor_statistics(all_descriptors)
        if a.scene_context:model.fit_observation_statistics(torch.cat([c['observation'] for c in train.values()]))
        model.freeze_world_train_feedback();fixed=frozen_digest(model)
        label='pair' if pair_weight else 'regression';folder=a.output/label;folder.mkdir()
        opt=torch.optim.AdamW(model.spatial_feedback.parameters(),lr=a.lr,weight_decay=1e-5)
        best_score=previous_score;best_step=None
        for step in range(1,a.steps+1):
            c=train[profiles[(step-1)%len(profiles)]]
            indices=torch.tensor(rng.integers(len(c['gate']),size=a.batch),device='cuda')
            batch={k:v[indices] for k,v in c.items()}
            pred=apply_feedback(model,batch,batch['descriptor'])
            correction=(pred-batch['baseline'])*native_scale(pred)
            desired=(batch['target']-batch['baseline'])*native_scale(pred)
            # Genuine observed correction differences, never fabricated wrong-future labels.
            perm=torch.arange(len(pred),device=pred.device).roll(1)
            difference=F.smooth_l1_loss(correction-correction[perm],desired-desired[perm],beta=.1)
            action,protection=protected_action_loss(pred,batch['target'],batch['baseline'],a.first_weight,a.joint_protection_weight)
            domain=(torch.relu(pred.abs()-1)*native_scale(pred)).square().amax((1,2)).mean()
            loss=action+domain+.1*correction.square().mean()+pair_weight*difference
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.spatial_feedback.parameters(),1.);opt.step()
            if step%a.eval_every==0 or step==a.steps:
                audits={n:audit(model,c,mean) for n,c in dev.items()};checks=selection(audits,previous_score,a.joint_protection_weight>0);current=aggregate(audits)
                row=dict(step=step,score=current,checks=checks,action_loss=float(action),pair_loss=float(difference),
                    joint_protection_loss=float(protection),audits=audits)
                with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(dict(variant=label,step=step,score=current,checks=checks)),flush=True)
                checkpoint=dict(schema='spatial_future_feedback_v1_NOT_DEPLOYABLE',parent=str(a.parent),parent_digest=parent_digest,
                    architecture='scene_context_future' if a.scene_context else ('contextual_future' if a.contextual else 'distinct_future'),channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank'],
                    adapter=model.adapter_state(),step=step,pair_weight=pair_weight,checks=checks,
                    first_weight=a.first_weight,joint_protection_weight=a.joint_protection_weight,execution_authorized=False)
                torch.save(checkpoint,folder/'last_NOT_DEPLOYABLE.pt')
                if all(checks.values()) and current<best_score:
                    best_score=current;best_step=step;torch.save(checkpoint,folder/'best_NOT_DEPLOYABLE.pt')
        if frozen_digest(model)!=fixed:raise RuntimeError('Frozen parent/world/statistics changed')
        chosen=folder/('best_NOT_DEPLOYABLE.pt' if best_step is not None else 'last_NOT_DEPLOYABLE.pt')
        selected=torch.load(chosen,map_location='cuda',weights_only=False);model.load_state_dict(selected['adapter'],strict=False)
        final={n:audit(model,c,mean) for n,c in dev.items()}
        result=dict(variant=label,selected_step=selected['step'],accepted=best_step is not None,checks=selection(final,previous_score,a.joint_protection_weight>0),
            frozen_world_and_parent_unchanged=True,development_audits=final,checkpoint=str(chosen))
        (folder/'final_audit.json').write_text(json.dumps(result,indent=2));results.append({k:v for k,v in result.items() if k!='development_audits'})
    report=dict(results=results,previous_score=previous_score,descriptor_common_energy_fraction=common_energy,
        training_steps_per_variant=a.steps,batch=a.batch,test_evaluated=False,robot_commands_sent=False,
        first_weight=a.first_weight,joint_protection_weight=a.joint_protection_weight,contextual=a.contextual,scene_context=a.scene_context,
        scope='Development-only after repeated model selection; parent fitted all demos. Not independent generalization or real grasp success.',
        controls='Five cross-episode donor draws, train-mean future, zero; observational interventions, not real physical counterfactuals')
    (a.output/'summary.json').write_text(json.dumps(report,indent=2));print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':main()
