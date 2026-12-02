"""Scene adaptation with exact finite-demo response protection, no robot I/O."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from tape_time_adapter import TimeAwareTapePolicy
from tape_response_protection import ResponseProtector
from tape_scene_constraints import domain_penalty,scene_constraint_scores
from audit_temporal_shadow import scene_prediction,metrics
from cache_timestamped_shadow import tensor_digest
from so101_wam import denormalize


@torch.no_grad()
def full_predictions(model,temporal):
    result={}
    for name,plans in temporal.plans.items():
        pairs=sorted(plans);chunks=[]
        for start in range(0,len(pairs),64):
            v,s,t,a,f,q,sp,dt=temporal.batch(pairs[start:start+64],name)
            chunks.append(model(v,s,t,sp,dt)[0].cpu())
        result[name]=torch.cat(chunks)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('adapter','scene','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--margin',type=float,default=.25)
    p.add_argument('--appearance-consistency',type=float,default=0.)
    p.add_argument('--motion-prior',action='store_true')
    p.add_argument('--motion-fraction',type=float,default=.9)
    p.add_argument('--hard-samples',type=int,default=0)
    a=p.parse_args()
    if not 0 < a.motion_fraction <= 1:raise ValueError('Motion fraction must be in (0, 1]')
    if not 0<=a.hard_samples<=16:raise ValueError('Hard sample count must be in [0, 16]')
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(73);rng=np.random.default_rng(73)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.35)
    parent=torch.load(a.adapter,map_location='cpu',weights_only=False)
    base,saved=load_policy(parent['source_checkpoint'])
    model=TimeAwareTapePolicy(base,parent['width']).cuda().eval();model.adapter.load_state_dict(parent['adapter'])
    for p in model.parameters():p.requires_grad_(False)
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root)
    frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    reference=full_predictions(model,temporal)
    scene=torch.load(a.scene,map_location='cpu',weights_only=False)
    if scene['schema']!='timestamped_unlabelled_shadow_v1' or scene['has_action_labels'] is not False:raise ValueError('Bad scene')
    if any(k in scene for k in ('actions','target_actions','future')):raise ValueError('Scene cannot have invented targets')
    if tensor_digest(base.backbone.state_dict())!=scene['backbone_digest']:raise ValueError('Visual encoder mismatch')
    scene_reference=scene_prediction(model,scene).cuda()
    sv,ss,sp,dt=[scene[k].cuda().float() for k in ('visual','state','spatial','timing')]
    groups={}
    for i,g in enumerate(scene.get('augmentation_group',list(range(len(ss))))):groups.setdefault(g,[]).append(i)
    partners={i:members for members in groups.values() for i in members}
    protection=ResponseProtector(base.spatial_observation_adapter,data.maps,max_relative_change=.5)
    motion_limits=None
    if a.motion_prior:
        firsts=[];steps=[];chunks=[]
        for ei,e in enumerate(data.episodes):
            pairs=[(ei,t) for t in range(data.c-1,len(e['state'])-data.h)]
            for start in range(0,len(pairs),64):
                _,qs,_,actions,_,_,_=data.batch(pairs[start:start+64])
                native=denormalize(actions);current=denormalize(qs[:,-1])
                firsts.append((native[:,0]-current).abs().cpu())
                steps.append(native.diff(dim=1).abs().amax(1).cpu())
                chunks.append((native-current[:,None]).abs().amax(1).cpu())
        motion_limits={name:torch.quantile(torch.cat(values),.99,dim=0).cuda()
                       for name,values in [('first',firsts),('step',steps),('chunk',chunks)]}
        (a.output/'measured_motion_prior.json').write_text(json.dumps({k:v.tolist() for k,v in motion_limits.items()},indent=2))
    weights=protection.weights
    for w in weights:w.requires_grad_(True)
    opt=torch.optim.Adam(weights,lr=3e-5)
    cfg=dict(calibration=str(a.scene),scene_has_action_labels=False,scene_is_training_data=True,
             source_adapter=str(a.adapter),protected_inputs=protection.reports,
             protected_windows={k:len(v) for k,v in reference.items()},
             margin_native=a.margin,appearance_consistency=a.appearance_consistency,
             motion_prior_enabled=a.motion_prior,motion_fraction=a.motion_fraction,
             hard_samples_per_batch=a.hard_samples,hard_mining_scope='Training calibration inputs only',
             motion_prior_scope='Empirical demo P99 regularizer, NOT a certified robot safety limit',
             unchanged_temporal_adapter=True,no_output_clipping=True,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(cfg,indent=2));print('SETUP '+json.dumps(cfg),flush=True)
    def hard_pool(prediction):
        scores=scene_constraint_scores(prediction,scene['state'].to(prediction),
            margin_native=a.margin,motion_limits=motion_limits,motion_fraction=a.motion_fraction)
        return scores.topk(min(32,len(scores))).indices.cpu().numpy()
    hard=hard_pool(scene_reference) if a.hard_samples else None
    for step in range(1,a.steps+1):
        sampled=rng.integers(0,len(ss),32)
        if a.hard_samples:sampled[:a.hard_samples]=rng.choice(hard,a.hard_samples,replace=False)
        ids=torch.as_tensor(sampled,device='cuda')
        pairids=torch.as_tensor([rng.choice(partners[int(i)]) for i in sampled],device='cuda')
        # Frozen eval-mode GRU still needs input gradients for visual adapters;
        # the native RNN supports this without enabling train-mode dropout.
        with torch.backends.cudnn.flags(enabled=False):
            pred,_=model(sv[ids],ss[ids],torch.ones(len(ids),device='cuda',dtype=torch.long),sp[ids],dt[ids])
            if a.appearance_consistency:
                other,_=model(sv[pairids],ss[pairids],torch.ones(len(ids),device='cuda',dtype=torch.long),sp[pairids],dt[pairids])
                invariance=(pred-other).square().mean()
            else:invariance=pred.new_zeros(())
        boundary=domain_penalty(pred,reduction='peak',margin_native=a.margin)
        # Preserve the prior proposal where compatible with the domain; this is
        # consistency regularization, NOT an action label or a stationary target.
        consistency=(pred-scene_reference[ids]).square().mean()
        motion=pred.new_zeros(())
        if motion_limits:
            scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
            movements={'first':(pred[:,0]-ss[ids,-1]).abs()*scale,
                       'step':pred.diff(dim=1).abs().amax(1)*scale,
                       'chunk':(pred-ss[ids,-1,None]).abs().amax(1)*scale}
            motion=sum((torch.relu((value-a.motion_fraction*motion_limits[k])/scale).square().amax(1).mean()
                        for k,value in movements.items()))
        loss=50000*(boundary+motion)+5*consistency+a.appearance_consistency*invariance
        opt.zero_grad();loss.backward()
        for w,g in zip(weights,protection.gradients([w.grad for w in weights])):w.grad=g
        torch.nn.utils.clip_grad_norm_(weights,1.);opt.step();trust=protection.restore()
        if step%50==0 or step==a.steps:
            calibration_prediction=scene_prediction(model,scene)
            if a.hard_samples:hard=hard_pool(calibration_prediction)
            sm=metrics(calibration_prediction,scene['state'])
            scale=calibration_prediction.new_tensor([100]*5+[50]+[100]*5+[50])
            sm['minimum_domain_clearance_native']=float(((1-calibration_prediction.abs())*scale).min())
            motion_excess=0.
            if motion_limits:
                movements={'first':(calibration_prediction[:,0]-scene['state'][:,-1]).abs()*scale,
                           'step':calibration_prediction.diff(dim=1).abs().amax(1)*scale,
                           'chunk':(calibration_prediction-scene['state'][:,-1,None]).abs().amax(1)*scale}
                motion_excess=max(float(torch.relu(value-motion_limits[k].cpu()).max()) for k,value in movements.items())
                sm['max_excess_over_demo_motion_p99_native']=motion_excess
            record=dict(step=step,loss=float(loss),calibration=sm,trust_region=trust)
            with (a.output/'metrics.jsonl').open('a') as out:out.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            if step>=150 and sm['minimum_domain_clearance_native']>=a.margin*.8 and motion_excess<=.02:break
    final=full_predictions(model,temporal)
    deltas={k:float((denormalize(v)-denormalize(reference[k])).abs().max()) for k,v in final.items()}
    allowed={f'base.spatial_observation_adapter.{i}.0.weight' for i in range(2)}
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v.detach().cpu(),frozen[k])]
    if set(changed)-allowed or max(deltas.values())>1e-4:raise RuntimeError('Protected model outputs changed')
    minimal={k:saved[k] for k in ('model_config','model_variant','rank','tasks','spatial_rank','task_manifest')}
    minimal.update(model=base.state_dict(),step=step,source_checkpoint=parent['source_checkpoint'])
    basepath=a.output/'protected_base_NOT_DEPLOYABLE.pt';torch.save(minimal,basepath)
    pack={k:v for k,v in parent.items() if k!='optimizer'}
    pack.update(step=step,source_checkpoint=str(basepath),source_step=step,
                adapter=model.adapter.state_dict(),execution_authorized=False,
                calibration_scene=str(a.scene),fresh_validation_required=True)
    torch.save(pack,a.output/'adapter_NOT_DEPLOYABLE.pt')
    result=dict(step=step,changed_weight_keys=changed,full_demo_max_output_change_native=deltas,
                calibration=sm,requires_fresh_readonly_validation=True,execution_authorized=False)
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE '+json.dumps(result),flush=True)


if __name__=='__main__':main()
