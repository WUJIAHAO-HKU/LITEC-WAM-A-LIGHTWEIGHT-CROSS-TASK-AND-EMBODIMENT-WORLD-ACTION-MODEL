"""Oracle-information diagnostic, never a deployable policy or real success result.

Matched initialization/batches/architecture/budget across predicted, teacher-action
predicted, oracle-observed future, and current-observation features. Oracle frames
occur under RECORDED actions, not the counterfactual proposed actions. No weights
are exported, no held-out test set is used, and no hardware interfaces are imported.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from spatial_future_feedback import ActionResidualFutureFeedback,ContextualFutureFeedback
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch,forecast_from
from train_distinct_future_feedback import native_scale,error_vector,measure,audit,frozen_digest
from cache_timestamped_shadow import tensor_digest

SOURCES=('predicted','teacher_action_predicted','oracle_observed','current_observation')


def describe_sources(model,current,predicted,teacher,observed):
    return dict(predicted=model.descriptor(predicted-current[:,None]),
        teacher_action_predicted=model.descriptor(teacher-current[:,None]),
        oracle_observed=model.descriptor(observed-current[:,None]),
        current_observation=model.descriptor(current[:,None].expand_as(predicted)))


@torch.no_grad()
def encode_sources(model,data,temporal,pairs,profile):
    values={k:[] for k in (*SOURCES,'baseline','target','gate','episode','anchor')};world=[]
    for start in range(0,len(pairs),32):
        selected=pairs[start:start+32]
        v,s,t,actions,_,_,sp,dt=get_batch(data,temporal,selected,profile)
        baseline,out=model(v,s,t,sp,dt,feedback='off')
        observed=model.tokens(torch.stack([data.maps[i][j+1:j+data.h+1] for i,j in selected]).float())
        teacher=forecast_from(model,out,actions)
        sources=describe_sources(model,out['current_tokens'],out['spatial_future'],teacher,observed)
        rows=dict(**sources,baseline=baseline,target=actions,
            gate=dt[...,[0,1,3,4,6]].amax((1,2)).clamp(0,1)*(t==1).to(baseline),
            episode=torch.tensor([i for i,j in selected],device=v.device),anchor=torch.tensor([j for i,j in selected],device=v.device))
        for k,val in rows.items():values[k].append(val.detach())
        current=out['current_tokens'][:,None]
        # Per-window, per-horizon MSE in exactly the same projected latent space.
        world.append(torch.stack([(out['spatial_future']-observed).square().mean((2,3,4)),
            (teacher-observed).square().mean((2,3,4)),(current-observed).square().mean((2,3,4)),
            (teacher-out['spatial_future']).square().mean((2,3,4))],1))
    result={k:torch.cat(v) for k,v in values.items()};stats=torch.cat(world)
    summary={k:dict(mse=float(stats[:,i].mean()),horizon_mse=stats[:,i].mean(0).tolist()) for i,k in enumerate(
        ('predicted','teacher_action_predicted','persistence','effect_of_action_condition_change'))}
    summary['windows']=len(pairs)
    return result,summary


def source_cache(c,source):
    return {**{k:c[k] for k in ('baseline','target','gate','episode','anchor')},'descriptor':c[source]}


@torch.no_grad()
def evaluate_sources(model,caches,source):
    result={}
    for name,c in caches.items():
        pred=model.actions_from_descriptor(c['baseline'],c[source],c['gate'])
        result[name]=measure(pred,c)
    return result


def score(metrics):return float(np.mean([m['score'] for name,m in metrics.items() if name!='nominal']))


def nonregression(metrics,baseline):
    return all(all(m[k]<=baseline[name][k]+1e-5 for k in ('action_mae','first_mae','gripper_mae'))
        and m['max_overshoot']<=baseline[name]['max_overshoot']+.01
        and m['violating_chunks']<=baseline[name]['violating_chunks'] for name,m in metrics.items())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','previous','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=200);p.add_argument('--lr',type=float,default=3e-5)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(960);torch.cuda.set_per_process_memory_fraction(.35)
    parent=TimestampedTapeInference(a.parent,device='cuda').model.eval()
    pack=torch.load(a.previous,map_location='cuda',weights_only=False)
    parent_digest=tensor_digest(parent.state_dict())
    if pack['parent_digest']!=parent_digest or pack['architecture']!='action_residual':raise ValueError('Unexpected parent/adapter')
    base=ActionResidualFutureFeedback(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).cuda().eval()
    if set(base.adapter_state())!=set(pack['adapter']):raise ValueError('Adapter key mismatch')
    base.load_state_dict(pack['adapter'],strict=False);base.requires_grad_(False)
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root);pools=make_pools(data,temporal)
    profiles=['recorded','train_6_10','train_8_6','train_drop'];dev_profiles=['nominal','recorded','dev_6p5_9','dev_9_7p5_drop']
    train={};dev={};world={}
    for split,names,destination in (('train',profiles,train),('dev',dev_profiles,dev)):
        for name in names:destination[name],world[split+'/'+name]=encode_sources(base,data,temporal,pools[name][split],name)
    baseline={name:measure(c['baseline'],c) for name,c in dev.items()}
    baseline_train={name:measure(c['baseline'],c) for name,c in train.items()}
    scope=dict(diagnostic_only=True,oracle_is_not_deployable=True,checkpoints_exported=False,robot_commands_sent=False,test_evaluated=False,
        source_definitions=dict(predicted='Forecast conditioned on frozen parent proposed actions',
            teacher_action_predicted='Forecast conditioned on recorded target action chunk: privileged diagnostic',
            oracle_observed='Actual t+1..t+8 frozen-encoder spatial features under recorded actions: privileged diagnostic',
            current_observation='Current spatial features only, no future information'),
        normalization='Identical train-only common-direction removal and RMS fitting rule per source; no development statistics',
        split='Purged temporal blocks; parent fitted all four demos; repeatedly-used development set, not unseen tasks/episodes',
        comparison='Same architecture/init/minibatches/loss/steps across sources. Best-dev and common final-step results both reported.',
        steps=a.steps,batch=a.batch,lr=a.lr,seeds=[961,962],baseline_dev=baseline,baseline_train=baseline_train,
        counts={split:{n:len(c['gate']) for n,c in caches.items()} for split,caches in [('train',train),('dev',dev)]})
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2));(a.output/'world_metrics.json').write_text(json.dumps(world,indent=2))
    print('SETUP '+json.dumps(dict(baseline_score=score(baseline),world_recorded=world['dev/recorded'])),flush=True)
    results=[];initial_digests={}
    for seed in (961,962):
        for source in SOURCES:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=ContextualFutureFeedback(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).cuda().eval()
            model.load_state_dict({k:v for k,v in pack['adapter'].items() if not k.startswith('spatial_feedback.')},strict=False)
            descriptors=torch.cat([c[source] for c in train.values()]);mean=descriptors.mean(0,keepdim=True)
            model.fit_descriptor_statistics(descriptors);model.freeze_world_train_feedback();fixed=frozen_digest(model)
            init=tensor_digest(model.spatial_feedback.state_dict())
            if seed in initial_digests and initial_digests[seed]!=init:raise RuntimeError('Unmatched initialization')
            initial_digests[seed]=init
            opt=torch.optim.AdamW(model.spatial_feedback.parameters(),lr=a.lr,weight_decay=1e-5)
            best_score=score(baseline);best_step=0;best_metrics=baseline
            best={k:v.detach().clone() for k,v in model.spatial_feedback.state_dict().items()}
            for step in range(1,a.steps+1):
                c=train[profiles[(step-1)%len(profiles)]];indices=torch.tensor(rng.integers(len(c['gate']),size=a.batch),device='cuda')
                b={k:v[indices] for k,v in c.items()};pred=model.actions_from_descriptor(b['baseline'],b[source],b['gate'])
                correction=(pred-b['baseline'])*native_scale(pred)
                action=error_vector(pred,b['target']).mean()
                domain=(torch.relu(pred.abs()-1)*native_scale(pred)).square().amax((1,2)).mean()
                loss=action+domain+.1*correction.square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.spatial_feedback.parameters(),1.);opt.step()
                if step%a.eval_every==0 or step==a.steps:
                    metrics=evaluate_sources(model,dev,source);fitting=evaluate_sources(model,train,source);value=score(metrics)
                    row=dict(source=source,seed=seed,step=step,dev_score=value,train_score=score(fitting),dev=metrics,train=fitting)
                    with (a.output/'curves.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    if value<best_score:
                        best_score=value;best_step=step;best_metrics=metrics
                        best={k:v.detach().clone() for k,v in model.spatial_feedback.state_dict().items()}
            final_metrics=metrics;final_fitting=fitting
            if frozen_digest(model)!=fixed:raise RuntimeError('Frozen components changed')
            model.spatial_feedback.load_state_dict(best)
            controls={name:audit(model,source_cache(c,source),mean) for name,c in dev.items()}
            # Same-head source swaps are supplementary distribution-shift probes only.
            swaps={other:evaluate_sources(model,dev,other) for other in SOURCES}
            result=dict(source=source,seed=seed,best_step=best_step,best_score=best_score,best_dev=best_metrics,
                final_step_score=score(final_metrics),final_dev=final_metrics,final_train=final_fitting,
                best_passes_nonregression=nonregression(best_metrics,baseline),controls=controls,same_head_source_swaps=swaps,
                frozen_parent_and_world_unchanged=True,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            (a.output/f'{source}_seed{seed}.json').write_text(json.dumps(result,indent=2))
            results.append({k:v for k,v in result.items() if k not in ('controls','same_head_source_swaps','final_train')})
            print('RESULT '+json.dumps(dict(source=source,seed=seed,best_step=best_step,best_score=best_score,
                final_step_score=score(final_metrics),final_train_score=score(final_fitting),nonregression=result['best_passes_nonregression'])),flush=True)
    if tensor_digest(parent.state_dict())!=parent_digest:raise RuntimeError('Parent changed')
    summary=dict(diagnostic_only=True,baseline_score=score(baseline),results=results,
        scope=scope['split'],oracle_caveat='Observed future under recorded actions, not a counterfactual simulator or attainable success rate',
        test_evaluated=False,checkpoints_exported=False,robot_commands_sent=False)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE diagnostic; no checkpoints exported',flush=True)


if __name__=='__main__':main()
