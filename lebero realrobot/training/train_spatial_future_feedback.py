"""Joint spatial-world/action adaptation with a frozen parent and explicit ablations."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_temporal import TimestampedTapeInference
from spatial_future_feedback import SpatialFutureFeedback,LocalVelocityFutureFeedback
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from cache_timestamped_shadow import tensor_digest


def make_pools(data,temporal):
    result={}
    profiles=['nominal','recorded','train_6_10','train_8_6','train_drop','dev_6p5_9','dev_9_7p5_drop']
    for profile in profiles:
        pools={name:[] for name in ('train','dev','test')}
        pairs=([(i,t) for i,e in enumerate(data.episodes) for t in range(data.c-1,len(e['state'])-data.h)]
               if profile=='nominal' else sorted(temporal.plans[profile]))
        for i,t in pairs:
            labels=data.episodes[i]['frame_split']
            if profile=='nominal':indices=list(range(t-data.c+1,t+1))
            else:
                plan=temporal.plans[profile][(i,t)]
                indices=plan['state']+plan['camera'][0]+plan['camera'][1]
                if max(indices)>t:raise ValueError('Future observations in history')
            indices=indices+list(range(t+1,t+data.h+1))
            for code,name in enumerate(('train','dev','test')):
                if bool((labels[indices]==code).all()):pools[name].append((i,t))
        if any(not pairs for pairs in pools.values()):raise ValueError('Empty temporal split')
        result[profile]=pools
    return result


def get_batch(data,temporal,pairs,profile):
    if profile!='nominal':return temporal.batch(pairs,profile)
    values=data.batch(pairs);v=values[0]
    return (*values,torch.zeros((*v.shape[:2],7),device=v.device))


def phase_mask(state,actions):
    scale=actions.new_tensor([100]*5+[50]+[100]*5+[50])
    return (((actions-state[:,-1,None])*scale)[...,[5,11]].abs().amax((1,2))>3)


def forecast_from(model,out,actions):
    extra={'velocity':out['velocity']} if 'velocity' in out else {}
    return model.forecast(out['context'],actions,out['current_tokens'],**extra)


@torch.no_grad()
def evaluate(model,data,temporal,pairs,profile,mode='on'):
    values={};phase=[];maximum_change=0.
    for start in range(0,len(pairs),32):
        selected=pairs[start:start+32]
        v,s,t,a,f,q,sp,dt=get_batch(data,temporal,selected,profile)
        pred,out=model(v,s,t,sp,dt,feedback=mode)
        targets=model.tokens(torch.stack([data.maps[i][j+1:j+data.h+1] for i,j in selected]).float())
        paired=forecast_from(model,out,pred)
        real=forecast_from(model,out,a)
        scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
        err=(pred-a).abs()*scale
        over=(torch.relu(pred.abs()-1)*scale).amax((1,2))
        maximum_change=max(maximum_change,float(((pred-out['baseline'])*scale).abs().max()))
        batch=dict(action_mae=err.mean((1,2)),first_mae=err[:,0].mean(1),
            gripper_mae=err[...,[5,11]].mean((1,2)),overshoot=over,
            world_mse_paired=(paired-targets).square().mean((1,2,3,4)),
            world_mse_recorded_actions=(real-targets).square().mean((1,2,3,4)),
            world_mse_persistence=(out['current_tokens'][:,None]-targets).square().mean((1,2,3,4)))
        for k,val in batch.items():values.setdefault(k,[]).append(val.cpu())
        phase.append(phase_mask(s,a).cpu())
    values={k:torch.cat(x) for k,x in values.items()};phase=torch.cat(phase)
    result={k:float(x.mean()) for k,x in values.items() if k!='overshoot'}
    result.update(windows=len(pairs),gripper_change_windows=int(phase.sum()),
        max_domain_overshoot_native=float(values['overshoot'].max()),
        violating_chunks=int((values['overshoot']>0).sum()),
        max_action_change_from_parent_native=maximum_change)
    if phase.any():
        result['gripper_change_action_mae']=float(values['action_mae'][phase].mean())
        result['gripper_change_gripper_mae']=float(values['gripper_mae'][phase].mean())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800);p.add_argument('--warmup',type=int,default=300)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--eval-every',type=int,default=300)
    p.add_argument('--architecture',choices=('flat','local_velocity'),default='flat')
    p.add_argument('--motion-weight',type=float,default=3.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(931);rng=np.random.default_rng(931)
    torch.cuda.set_per_process_memory_fraction(.35)
    parent=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    frozen_digest=tensor_digest(parent.state_dict())
    cls=LocalVelocityFutureFeedback if a.architecture=='local_velocity' else SpatialFutureFeedback
    model=cls(parent).cuda().eval()
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root)
    pools=make_pools(data,temporal)
    with torch.no_grad():
        train_maps=torch.cat([maps[e['frame_split']==0].float() for maps,e in zip(data.maps,data.episodes)])
        tokens=train_maps.flatten(-2).transpose(-1,-2)@model.projection
        scale=tokens.square().mean((0,2)).sqrt().clamp_min(.001)
        model.token_scale.copy_(scale[:,None]);del train_maps,tokens
    audits=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    baseline={name:evaluate(model,data,temporal,pools[name]['dev'],name,'off') for name in audits}
    v,s,t,_,_,_,sp,dt=get_batch(data,temporal,pools['nominal']['train'][:16],'nominal')
    with torch.no_grad():
        initial,out=model(v,s,t,sp,dt)
        if not torch.equal(initial,out['baseline']):raise RuntimeError('Initial action parity failed')
    count=sum(x.numel() for x in model.parameters() if x.requires_grad)
    scope=dict(parent=str(a.parent),parent_digest=frozen_digest,added_trainable_parameters=count,
        profiles={name:{k:len(v) for k,v in pool.items()} for name,pool in pools.items()},
        targets='Fixed frozen-encoder spatial grid -> fixed 32-channel orthogonal projection, train-only scale',
        phase_definition='Recorded gripper command differs from current gripper state by >3 native units; NOT contact/success labels',
        split_scope='Purged held-out blocks for NEW branch only. Parent fitted on all four demos; not independent policy generalization.',
        architecture=a.architecture,motion_weight=a.motion_weight,
        pathway='Frozen shared experts -> trainable spatial residual predictor -> bias-free feedback -> frozen action flow',
        automatic_deployment=False,robot_commands_sent=False,baseline_dev=baseline)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2));print('SETUP '+json.dumps(scope),flush=True)
    phase_pools={}
    train_profiles=['nominal','recorded','train_6_10','train_8_6','train_drop']
    for profile in train_profiles:
        selected=[]
        for pair in pools[profile]['train']:
            i,j=pair;e=data.episodes[i]
            if bool(phase_mask(e['state'][j:j+1][None],e['action'][j:j+data.h][None])[0]):selected.append(pair)
        phase_pools[profile]=selected
    dynamics_parameters=[p for name,p in model.named_parameters() if p.requires_grad and not name.startswith('spatial_feedback.')]
    opt=torch.optim.AdamW([dict(params=dynamics_parameters,lr=3e-4),
                         dict(params=model.spatial_feedback.parameters(),lr=1e-4)],weight_decay=1e-5)
    baseline_score=float(np.mean([m['action_mae']+.5*m['first_mae']+m['gripper_mae'] for m in baseline.values()]))
    best_score=baseline_score;best_step=None
    def save(path,step,metrics):
        torch.save(dict(schema='spatial_future_feedback_v1_NOT_DEPLOYABLE',parent=str(a.parent),parent_digest=frozen_digest,
            adapter=model.adapter_state(),architecture=a.architecture,channels=model.channels,rank=128,feedback_rank=64,step=step,
            metrics=metrics,execution_authorized=False),path)
    for step in range(1,a.steps+1):
        profile=train_profiles[(step-1)%len(train_profiles)];pool=pools[profile]['train']
        pairs=[pool[i] for i in rng.integers(len(pool),size=a.batch)]
        phase_pool=phase_pools[profile]
        if phase_pool:pairs[:a.batch//2]=[phase_pool[i] for i in rng.integers(len(phase_pool),size=a.batch//2)]
        v,s,t,actions,f,q,sp,dt=get_batch(data,temporal,pairs,profile)
        pred,out=model(v,s,t,sp,dt)
        with torch.no_grad():
            targets=model.tokens(torch.stack([data.maps[i][j+1:j+data.h+1] for i,j in pairs]).float())
            movement=(targets-out['current_tokens'][:,None]).abs().mean(-1)
            importance=1+a.motion_weight*(movement/movement.mean((1,2,3),keepdim=True).clamp_min(.01)).clamp(max=2)
        forecast=forecast_from(model,out,actions)
        world_loss=((forecast-targets).square().mean(-1)*importance).mean()
        free_loss=((out['spatial_future']-targets).square().mean(-1)*importance).mean()
        scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
        err=(pred-actions)*scale
        action_loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=1.)+F.smooth_l1_loss(err[:,0],torch.zeros_like(err[:,0]),beta=1.)
        action_loss=action_loss+2*F.smooth_l1_loss(err[...,[5,11]],torch.zeros_like(err[...,[5,11]]),beta=1.)
        domain=(torch.relu(pred.abs()-1)*scale).square().amax((1,2)).mean()
        preserve=((pred-out['baseline'])*scale).square().mean()
        loss=world_loss+.25*free_loss
        if step>a.warmup:loss=loss+action_loss+10*domain+.02*preserve
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite optimization')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step()
        if step%a.eval_every==0 or step==a.steps:
            metrics={name:evaluate(model,data,temporal,pools[name]['dev'],name) for name in audits}
            score=float(np.mean([m['action_mae']+.5*m['first_mae']+m['gripper_mae'] for m in metrics.values()]))
            acceptable=all(metrics[name]['max_domain_overshoot_native']<=baseline[name]['max_domain_overshoot_native']+.05 for name in audits)
            acceptable=acceptable and all(metrics['nominal'][key]<=baseline['nominal'][key]*1.02+.005 for key in ('action_mae','first_mae','gripper_mae'))
            acceptable=acceptable and all(metrics[name]['world_mse_paired']<metrics[name]['world_mse_persistence'] for name in ('nominal','recorded'))
            row=dict(step=step,world_loss=float(world_loss),action_loss=float(action_loss),domain_loss=float(domain),
                metrics=metrics,selection_score=score,selection_guard_passed=acceptable)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            save(a.output/'last_NOT_DEPLOYABLE.pt',step,metrics)
            if step>a.warmup and acceptable and score<best_score:
                best_score=score;best_step=step;save(a.output/'best_NOT_DEPLOYABLE.pt',step,metrics)
    chosen=a.output/('best_NOT_DEPLOYABLE.pt' if best_step is not None else 'last_NOT_DEPLOYABLE.pt')
    pack=torch.load(chosen,map_location='cuda',weights_only=False)
    expected=set(model.adapter_state());loaded=set(pack['adapter'])
    if expected!=loaded:raise ValueError('Adapter schema mismatch')
    model.load_state_dict(pack['adapter'],strict=False)
    final={}
    for name in audits:
        final[name]={mode:evaluate(model,data,temporal,pools[name]['test'],name,mode) for mode in ('off','on','zero','shuffled')}
        if final[name]['zero']['max_action_change_from_parent_native']>1e-4:
            raise RuntimeError('World feedback bypass detected')
    unchanged=tensor_digest(parent.state_dict())==frozen_digest
    if not unchanged:raise RuntimeError('Frozen parent changed')
    result=dict(selected_checkpoint=str(chosen),selected_step=pack['step'],development_guard_passed=best_step is not None,
        parent_bitwise_unchanged=unchanged,final_test=final,added_trainable_parameters=count,
        execution_authorized=False,scope=scope['split_scope'])
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2));print('COMPLETE '+json.dumps(result),flush=True)


if __name__=='__main__':main()
