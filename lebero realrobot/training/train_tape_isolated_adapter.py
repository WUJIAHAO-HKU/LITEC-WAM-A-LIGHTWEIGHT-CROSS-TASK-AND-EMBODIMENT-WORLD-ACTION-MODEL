"""Offline two-path control: shared frozen weights, gripper-only timing adaptation.

Two evaluations of the frozen action/world stack; NOT a free latency improvement.
No recorded future labels, episode IDs, or phase IDs enter policy inference.
"""
import argparse
import json
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData, PROFILES
from train_spatial_future_feedback import make_pools, get_batch
from train_tape_isolated_gripper import encode, summarize, additional_checks
from train_tape_balanced_convergence import phase_bucket
from center_timing_hold_bias import report_checks
from repair_tape_transition_timing import score
from train_distinct_future_feedback import native_scale
from tape_gripper_residual import ARM_INDICES
from cache_timestamped_shadow import tensor_digest


RATE_AUGMENTATIONS = {
    'train_aug_0': (5.75, 8.75, .02, 10410),
    'train_aug_1': (7.25, 6.75, .03, 10411),
    'train_aug_2': (8.5, 10.5, .02, 10412),
    'train_aug_3': (10.75, 7.25, .03, 10413),
    'train_aug_4': (6.25, 11.25, .02, 10414),
    'train_aug_5': (9.5, 5.75, .03, 10415),
    'train_aug_6': (11.5, 8.25, .02, 10416),
    'train_aug_7': (7.75, 9.75, .03, 10417),
}


def augmented_training_pairs(data, temporal, name):
    pairs=[]
    for (i,t),plan in sorted(temporal.plans[name].items()):
        history=plan['state']+plan['camera'][0]+plan['camera'][1]
        if max(history)>t:raise RuntimeError('Noncausal augmented history')
        indices=history+list(range(t+1,t+data.h+1))
        if bool((data.episodes[i]['frame_split'][indices]==0).all()):
            pairs.append((i,t))
    if not pairs:raise RuntimeError('No purged training windows for '+name)
    return pairs


class IsolatedTimingPolicy(nn.Module):
    def __init__(self, parent, candidate_layer):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.candidate_layer = copy.deepcopy(candidate_layer).requires_grad_(True)

    def forward(self, visual, state, task, spatial, timing):
        with torch.no_grad():
            baseline, _ = self.parent(visual, state, task, spatial, timing)
        replacement = {'adapter.2.weight': self.candidate_layer.weight,
                       'adapter.2.bias': self.candidate_layer.bias}
        proposal, out = functional_call(self.parent, replacement, (visual,state,task,spatial,timing), strict=False)
        result = baseline.clone()
        result[..., [5,11]] = proposal[..., [5,11]]
        return result, out


def guard(metrics, original, anchor):
    return {**report_checks(metrics, original, anchor), **additional_checks(metrics, original)}


def objective(metrics, original, anchor):
    violations = []
    for n,m in metrics.items():
        b = original[n]
        violations += [max(0,m[k]-b[k]) for k in ('action_mae','first_mae','gripper_mae')]
        violations += [max(0,x-y) for x,y in zip(m['first_joint_mae'],b['first_joint_mae'])]
        violations += [max(0,m['gripper_mae']-anchor[n]['gripper_mae'])]
        for ph in ('arm_moving','holding'):
            if ph in m['phase']:
                violations += [max(0,m['phase'][ph]['first_mae']-b['phase'][ph]['first_mae'])]
        for e,v in m['episode'].items():
            violations += [max(0,v[k]-b['episode'][e][k]) for k in ('action_mae','first_mae','gripper_mae')]
        violations += [max(0,m['max_overshoot']-b['max_overshoot'])]
    return score(metrics) + 20*sum(violations)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--min-steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=250)
    p.add_argument('--lr',type=float,default=2e-7)
    p.add_argument('--rate-augmentation',action='store_true')
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    scope=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve=lambda x:(root/x).resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2); torch.manual_seed(1031)
    torch.cuda.set_per_process_memory_fraction(.65)
    rng=np.random.default_rng(1031)
    parent_path=resolve(scope['parent'])
    candidate_path=root/'tape_balanced_convergence_20260921_v1/best_research_NOT_DEPLOYABLE.pt'
    parent=TimestampedTapeInference(parent_path,device='cuda').model.eval().requires_grad_(False)
    candidate=TimestampedTapeInference(candidate_path,device='cuda').model.eval().requires_grad_(False)
    fixed={k:v for k,v in parent.state_dict().items() if not k.startswith('adapter.2.')}
    if tensor_digest(fixed)!=tensor_digest({k:v for k,v in candidate.state_dict().items() if not k.startswith('adapter.2.')}):
        raise RuntimeError('Candidates differ outside last timing layer')
    parent_before=tensor_digest(parent.state_dict())
    model=IsolatedTimingPolicy(parent,candidate.adapter[-1]).cuda().eval()
    data=SpatialData(resolve(scope['cache']),resolve(scope['spatial']))
    if args.rate_augmentation:
        PROFILES.update(RATE_AUGMENTATIONS)
    temporal=TemporalData(data,resolve(scope['data_root'])); pools=make_pools(data,temporal)
    profiles=['recorded','train_6_10','train_8_6','train_drop']
    if args.rate_augmentation:
        for name in RATE_AUGMENTATIONS:
            # The extra profiles only have TRAIN windows; no added development
            # examples and no test-set access. Existing evaluation stays fixed.
            pools[name]={'train':augmented_training_pairs(data,temporal,name)}
        profiles+=list(RATE_AUGMENTATIONS)
    audits=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    train={}; dev={}
    for names,split,dest in [(profiles,'train',train),(audits,'dev',dev)]:
        for n in names:
            dest[n]=encode(parent,candidate,data,temporal,pools[n][split],n)
            print('CACHE',split,n,flush=True)
    original={n:summarize(c['baseline'],c) for n,c in dev.items()}
    anchor={n:summarize(c['candidate'],c) for n,c in dev.items()}
    groups={}
    for n,c in train.items():
        keys=sorted({(int(e),phase_bucket(ph)) for e,ph in zip(c['episode'],c['phase_names'])})
        groups[n]=[np.array([i for i,(e,ph) in enumerate(zip(c['episode'].tolist(),c['phase_names'])) if (e,phase_bucket(ph))==key]) for key in keys]

    @torch.no_grad()
    def evaluate():
        metrics={}
        for n,c in dev.items():
            values=[]
            for start in range(0,len(pools[n]['dev']),64):
                pairs=pools[n]['dev'][start:start+64]
                v,s,t,_,_,_,sp,dt=get_batch(data,temporal,pairs,n)
                pred=model(v,s,t,sp,dt)[0]; values.append(pred)
            pred=torch.cat(values)
            if not torch.equal(pred[...,ARM_INDICES],c['baseline'][...,ARM_INDICES]):
                raise RuntimeError('Arms must be exactly unchanged')
            if n=='nominal' and not torch.equal(pred,c['baseline']):
                raise RuntimeError('Nominal must be exactly unchanged')
            metrics[n]=summarize(pred,c)
        return metrics

    initial=evaluate()
    metadata=dict(parent=str(parent_path),candidate=str(candidate_path),
        trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        architecture='One frozen parent; second functional evaluation replacing only timing adapter final layer; use only its gripper outputs',
        inference_cost='Two shared-base forward evaluations, NOT a single-forward deployment model',
        scope='Reused within-demo development blocks; base saw all four demos; NOT an independent generalization estimate',
        phase_labels='Command transitions for training sampling only, not verified physical contact labels or inference inputs',
        rate_augmentation=RATE_AUGMENTATIONS if args.rate_augmentation else {},
        train_profile_counts={n:len(pools[n]['train']) for n in profiles},
        validation_profiles_unchanged=audits,
        arguments=vars(args)|{'output':str(args.output)},original_dev=original,starting_dev=initial,
        execution_authorized=False,robot_commands_sent=False,test_evaluated=False,real_success_rate=None)
    (args.output/'scope.json').write_text(json.dumps(metadata,indent=2))
    print('SETUP',json.dumps(dict(trainable=metadata['trainable_parameters'],score=score(initial),checks=guard(initial,original,anchor))),flush=True)
    source=torch.load(candidate_path,map_location='cpu',weights_only=False)
    best=objective(initial,original,anchor); best_step=0; eligible=None; best_ok=float('inf'); stale=0
    opt=torch.optim.AdamW(model.candidate_layer.parameters(),lr=args.lr,weight_decay=0)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5,min_lr=1e-9)

    def save(filename,step,metrics):
        layer={k:v.detach().cpu().clone() for k,v in model.candidate_layer.state_dict().items()}
        torch.save(dict(schema='isolated_timing_gripper_v1_NOT_DEPLOYABLE',parent=str(parent_path),
            candidate_layer=layer,step=step,metrics=metrics,checks=guard(metrics,original,anchor),
            execution_authorized=False,fresh_validation_required=True,inference_cost=metadata['inference_cost']),args.output/filename)

    save('best_research_NOT_DEPLOYABLE.pt',0,initial)
    losses=[]
    for step in range(1,args.steps+1):
        n=profiles[(step-1)%len(profiles)]; c=train[n]
        # Half ordinary windows, half episode/command-phase balanced windows.
        indices=[int(rng.integers(len(pools[n]['train']))) for _ in range(args.batch//2)]
        order=rng.permutation(len(groups[n]))
        indices += [int(rng.choice(groups[n][order[i%len(order)]])) for i in range(args.batch-len(indices))]
        pairs=[pools[n]['train'][i] for i in indices]
        v,s,t,target,_,_,sp,dt=get_batch(data,temporal,pairs,n)
        replacement={'adapter.2.weight':model.candidate_layer.weight,'adapter.2.bias':model.candidate_layer.bias}
        # Only grippers contribute gradients: equivalent to full mixed forward.
        proposal,_=functional_call(parent,replacement,(v,s,t,sp,dt),strict=False)
        pred=proposal[...,[5,11]]
        base=c['baseline'][indices][...,[5,11]]; prior=c['candidate'][indices][...,[5,11]]
        target=target[...,[5,11]]
        err=(pred-target).abs()*50; old=(base-target).abs()*50
        previous=(prior-target).abs()*50
        # Protect against the better parent/candidate error per training window.
        protected=torch.relu(err-torch.minimum(old,previous))
        preserve=((pred-prior)*50).square()
        domain=(torch.relu(pred.abs()-1)*50).square().amax((1,2)).mean()
        loss=err.mean()+2*err[:,0].mean()+10*(protected.mean()+protected[:,0].mean())+5*preserve.mean()+10*domain
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.candidate_layer.parameters(),1.);opt.step()
        losses.append(float(loss.detach()))
        if step%args.eval_every and step!=args.steps:continue
        metrics=evaluate(); flags=guard(metrics,original,anchor); obj=objective(metrics,original,anchor)
        improved=obj<best-1e-6
        if improved:
            best=obj;best_step=step;save('best_research_NOT_DEPLOYABLE.pt',step,metrics)
        if all(flags.values()) and score(metrics)<best_ok:
            best_ok=score(metrics);eligible=step;save('best_guarded_NOT_DEPLOYABLE.pt',step,metrics)
        stale=0 if improved else stale+1
        row=dict(step=step,mean_train_loss=float(np.mean(losses)),score=score(metrics),objective=obj,checks=flags,
            best_step=best_step,eligible_step=eligible,lr=opt.param_groups[0]['lr'],stale=stale,metrics=metrics)
        losses.clear()
        with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
        scheduler.step(obj);save('last_NOT_DEPLOYABLE.pt',step,metrics)
        torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),args.output/'optimizer.pt')
        if tensor_digest(parent.state_dict())!=parent_before:raise RuntimeError('Frozen parent changed')
        if step>=args.min_steps and stale>=16:break
    selected=args.output/('best_guarded_NOT_DEPLOYABLE.pt' if eligible else 'best_research_NOT_DEPLOYABLE.pt')
    pack=torch.load(selected,map_location='cpu',weights_only=False)
    result=dict(completed_steps=step,selected_step=pack['step'],checks=pack['checks'],selected=str(selected),
        accepted_on_reused_development=eligible is not None,base_unchanged=True,
        stop_reason='Development plateau' if step<args.steps else 'Maximum step budget',
        execution_authorized=False,test_evaluated=False,real_success_rate=None)
    (args.output/'final_audit.json').write_text(json.dumps(result,indent=2));print('COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':main()
