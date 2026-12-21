"""Fit 16 horizon/gripper gains on frozen TRAIN proposals, never on development targets."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tape_horizon_calibration import HorizonCalibration,HorizonCalibratedTimingPolicy
from train_tape_isolated_adapter import objective,guard,IsolatedTimingPolicy
from train_tape_isolated_gripper import summarize
from repair_tape_transition_timing import score
from train_tape_balanced_convergence import phase_bucket
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import get_batch
from train_distinct_future_feedback import native_scale
from tape_gripper_residual import ARM_INDICES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6000)
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    root=Path(__file__).resolve().parent
    torch.set_num_threads(2);torch.manual_seed(1041)
    pack=torch.load(root/'tape_gripper_rate_windows_20260921_v1/frozen_proposals.pt',weights_only=False)
    cache={split:{n:{k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in c.items()} for n,c in values.items()}
           for split,values in pack['cache'].items()}
    train,dev=cache['train'],cache['dev']
    original={n:summarize(c['baseline'],c) for n,c in dev.items()}
    anchor={n:summarize(c['candidate'],c) for n,c in dev.items()}
    model=HorizonCalibration().cuda()
    base=torch.cat([c['baseline'] for c in train.values()]);cand=torch.cat([c['candidate'] for c in train.values()])
    target=torch.cat([c['target'] for c in train.values()])
    reference=(base[..., [5,11]]-target[..., [5,11]]).abs()*50
    prior=(cand[..., [5,11]]-target[..., [5,11]]).abs()*50
    group_ids=[]; group_keys=[];offset=0
    for n,c in train.items():
        for e,ph in zip(c['episode'].tolist(),c['phase_names']):
            key=(n,e,phase_bucket(ph))
            if key not in group_keys:group_keys.append(key)
            group_ids.append(group_keys.index(key))
    gids=torch.tensor(group_ids,device='cuda');counts=torch.bincount(gids,minlength=len(group_keys)).float()
    # Each profile/episode receives equal total mass; phase weights are kept
    # moderate rather than making single-frame rare transitions dominate.
    sampling=[]
    for n,c in train.items():
        ep=c['episode'];ec=torch.bincount(ep,minlength=4)
        sampling.extend([1./(4*4*int(ec[int(e)])) for e in ep])
    sampling=torch.tensor(sampling,device='cuda')

    def grouped(x):
        sums=torch.zeros((len(group_keys),8,2),device='cuda')
        sums.index_add_(0,gids,x)
        return sums/counts[:,None,None]

    reference_groups=grouped(reference);prior_groups=grouped(prior)
    original_score=score(original)
    with torch.no_grad():
        initial={n:summarize(model(c['baseline'],c['candidate']),c) for n,c in dev.items()}
    best=objective(initial,original,anchor);beststep=0;besteligible=float('inf');eligible=None;stale=0
    metadata=dict(parent=pack['parent'],candidate=pack['candidate'],trainable_parameters=16,
        scope='TRAIN-only fitting; reused within-demonstration development for selection; NOT independent generalization or task success',
        architecture='Fixed shared parent plus candidate timing layer, 16 horizon/gripper gains, two shared-base forward passes',
        original_dev=original,starting_dev=initial,labels_shifted=False,robot_commands_sent=False,test_evaluated=False,
        execution_authorized=False,real_success_rate=None,train_group_keys=group_keys)
    (a.output/'scope.json').write_text(json.dumps(metadata,indent=2))
    opt=torch.optim.Adam([model.weights],lr=.002)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=6,min_lr=1e-6)
    def save(name,step,metrics):
        torch.save(dict(schema='horizon_calibrated_timing_gripper_v1_NOT_DEPLOYABLE',parent=pack['parent'],candidate=pack['candidate'],
            gains=model.weights.detach().cpu().clone(),step=step,metrics=metrics,checks=guard(metrics,original,anchor),
            execution_authorized=False,fresh_validation_required=True),a.output/name)
    save('best_research_NOT_DEPLOYABLE.pt',0,initial)
    print('SETUP',json.dumps(dict(score=score(initial),parent_score=original_score,checks=guard(initial,original,anchor),train_windows=len(base))),flush=True)
    for step in range(1,a.steps+1):
        prediction=model(base,cand)
        err=(prediction[..., [5,11]]-target[..., [5,11]]).abs()*50
        groups=grouped(err)
        action=((err.mean((1,2))+.5*err[:,0].mean(1))*sampling).sum()
        # Non-regression at train-group resolution; no development examples enter backward().
        excess=torch.relu(groups-reference_groups)
        retained=torch.relu(groups.mean((1,2))-prior_groups.mean((1,2)))
        loss=action+5*(excess.mean()+excess[:,0].mean())+retained.mean()+1e-5*(model.weights-1).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():model.weights.clamp_(0,2)
        if step%100 and step!=a.steps:continue
        with torch.no_grad():
            metrics={n:summarize(model(c['baseline'],c['candidate']),c) for n,c in dev.items()}
            for n,c in dev.items():
                proposal=model(c['baseline'],c['candidate'])
                assert torch.equal(proposal[...,ARM_INDICES],c['baseline'][...,ARM_INDICES])
                if n=='nominal':assert torch.equal(proposal,c['baseline'])
        obj=objective(metrics,original,anchor);flags=guard(metrics,original,anchor)
        if obj<best-1e-6:
            best=obj;beststep=step;stale=0;save('best_research_NOT_DEPLOYABLE.pt',step,metrics)
        else:stale+=1
        if all(flags.values()) and score(metrics)<besteligible:
            besteligible=score(metrics);eligible=step;save('best_guarded_NOT_DEPLOYABLE.pt',step,metrics)
        row=dict(step=step,loss=float(loss.detach()),score=score(metrics),objective=obj,checks=flags,
            best_step=beststep,eligible_step=eligible,weights=model.weights.detach().cpu().tolist(),metrics=metrics)
        with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k not in ('metrics','weights')}),flush=True)
        scheduler.step(float(loss.detach()))
        save('last_NOT_DEPLOYABLE.pt',step,metrics)
        if step>=2000 and stale>=20:break
    selected=a.output/('best_guarded_NOT_DEPLOYABLE.pt' if eligible else 'best_research_NOT_DEPLOYABLE.pt')
    chosen=torch.load(selected,weights_only=False)
    with torch.no_grad():model.weights.copy_(chosen['gains'].cuda())
    # Verify that cached training/evaluation predictions reproduce actual inference.
    config=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve=lambda x:(root/x).resolve()
    parent=TimestampedTapeInference(pack['parent'],device='cuda').model.eval().requires_grad_(False)
    candidate=TimestampedTapeInference(pack['candidate'],device='cuda').model.eval().requires_grad_(False)
    deployed=HorizonCalibratedTimingPolicy(IsolatedTimingPolicy(parent,candidate.adapter[-1]),model).eval()
    data=SpatialData(resolve(config['cache']),resolve(config['spatial']));temporal=TemporalData(data,resolve(config['data_root']))
    c=dev['recorded'];pairs=c['pairs'][:16]
    v,s,t,_,_,_,sp,dt=get_batch(data,temporal,pairs,'recorded')
    with torch.no_grad():
        pred=deployed(v,s,t,sp,dt)[0];cached=model(c['baseline'][:16],c['candidate'][:16])
        maxdiff=float(((pred-cached)*native_scale(pred)).abs().max())
    if maxdiff>.002:raise RuntimeError(f'Live/cache discrepancy: {maxdiff}')
    torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=scheduler.state_dict()),a.output/'optimizer.pt')
    result=dict(completed_steps=step,selected_step=chosen['step'],selected=str(selected),checks=chosen['checks'],
        accepted_on_reused_development=eligible is not None,cached_live_max_native_difference=maxdiff,
        parent_score=original_score,selected_score=score(chosen['metrics']),gains=chosen['gains'].tolist(),
        stop_reason='Development plateau' if step<a.steps else 'Budget complete',
        robot_commands_sent=False,test_evaluated=False,real_success_rate=None,execution_authorized=False)
    (a.output/'final_audit.json').write_text(json.dumps(result,indent=2));print('COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':main()
