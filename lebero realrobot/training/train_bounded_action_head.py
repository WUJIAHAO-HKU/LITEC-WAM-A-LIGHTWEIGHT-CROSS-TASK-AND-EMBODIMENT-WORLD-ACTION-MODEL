"""Train the opt-in bounded output head on real actions only; no robot access."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from infer_tape_e2e import load_candidate
from bounded_action import MODE,configure_action_bound,inverse_bounded_action
from tape_boundary_audit import SavedScenes
from tape_e2e import forward_rgb
from audit_tape_e2e_stress import perturb
from repair_tape_boundaries import precision_loss
from validate_command_future_feedback import metrics
from train_so101_wam import atomic_save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--lr',type=float,default=2e-6)
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(2421)
    torch.cuda.set_per_process_memory_fraction(.75)
    rng=np.random.default_rng(2421)
    model,pack=load_candidate(a.checkpoint,'cuda');scenes=SavedScenes();pairs=scenes.pairs['recorded']
    contexts=[];currents=[];targets=[];teachers=[];sections={};cursor=0
    kinds=('clean','global_dim','brighter','global_shift','wrist_shift')
    with torch.no_grad():
        for kind in kinds:
            sections[kind]=(cursor,cursor+len(pairs));cursor+=len(pairs)
            for start in range(0,len(pairs),32):
                rgb,state,task,dt,target=scenes.batch(pairs[start:start+32])
                if kind!='clean':rgb=perturb(rgb,kind)
                configure_action_bound(model.base,None)
                teacher=forward_rgb(model,rgb,state,task,dt)[0]
                configure_action_bound(model.base,MODE)
                pred,out,_=forward_rgb(model,rgb,state,task,dt)
                contexts.append(out['condition'].detach());currents.append(out['current'].detach())
                targets.append(target);teachers.append(teacher)
            print('CACHED',kind,len(pairs),flush=True)
    context,current,target,teacher=[torch.cat(v) for v in (contexts,currents,targets,teachers)]
    inverse=inverse_bounded_action(target)
    configure_action_bound(model.base,MODE)
    model.requires_grad_(False);model.base.action_flow.requires_grad_(True)
    params=list(model.base.action_flow.parameters());opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    baseline={k:metrics(teacher[s:e],target[s:e]) for k,(s,e) in sections.items()}
    clean_count=len(pairs)
    near=np.flatnonzero((target[:clean_count].abs()>.97).any((-1,-2)).cpu().numpy())
    startup=np.array([i for i,(_,t) in enumerate(pairs) if t<30])
    if not len(near):near=np.arange(clean_count)
    if not len(startup):startup=near
    episode_ids={i:np.array([k for k,(ep,_) in enumerate(pairs) if ep==i]) for i in range(len(scenes.data.episodes))}
    baseline_ep={str(i):metrics(teacher[ids],target[ids]) for i,ids in episode_ids.items()}
    scope=dict(source=str(a.checkpoint),action_parameterization=MODE,trainable_component='base.action_flow',
        trainable_parameters=sum(x.numel() for x in params),steps=a.steps,lr=a.lr,
        clean_demo_windows=clean_count,total_augmented_windows=len(target),batch_size=64,
        equivalent_clean_passes=a.steps*48/clean_count,
        action_labels='Original recorded follower_goal only, never model-generated model-generated labels',
        flow_target='Inverse bounded demonstrated action minus current state, encoded in existing action codec',
        bounded_seed_and_anchor=True,baseline=baseline,baseline_per_episode=baseline_ep,
        metrics_scope='Training-demonstration fit and perturbation robustness; not task success',
        execution_authorized=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2))
    @torch.no_grad()
    def evaluate():
        pred=torch.cat([model.base.flow_prediction(dict(condition=context[i:i+128],current=current[i:i+128]))
                        for i in range(0,len(target),128)])
        if not torch.isfinite(pred).all() or (pred.abs()>1).any():raise RuntimeError('Bounded head invariant failed')
        result={k:metrics(pred[s:e],target[s:e]) for k,(s,e) in sections.items()}
        per_ep={str(i):metrics(pred[ids],target[ids]) for i,ids in episode_ids.items()}
        return result,per_ep
    before,ep_before=evaluate()
    (a.output/'untrained_parameterization.json').write_text(json.dumps(dict(metrics=before,per_episode=ep_before),indent=2))
    best=float('inf');best_step=None;started=time.monotonic()
    for step in range(1,a.steps+1):
        ids=np.concatenate((rng.integers(clean_count,size=32),rng.choice(near,8),rng.choice(startup,8),
                            rng.integers(clean_count,len(target),size=16)))
        idx=torch.as_tensor(ids,device='cuda')
        out=dict(condition=context[idx],current=current[idx])
        raw=model.base.flow_unbounded_prediction(out)
        pred=model.base.bound_action(raw)
        # Same parameterization is used for endpoint supervision and inference;
        # preactivation labels are reparameterized rather than simply clipped.
        latent=model.base.action_codec.encode(inverse[idx]-current[idx])
        loss=(precision_loss(pred[:48],target[idx[:48]])+.25*precision_loss(pred[48:],target[idx[48:]])
              +.15*precision_loss(raw,inverse[idx])
              +.05*model.base.action_flow.training_loss(context[idx],latent))
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training objective')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
        if step%200 and step!=a.steps:continue
        result,ep=evaluate();c=result['clean'];b=baseline['clean']
        checks={k:c[k]<=b[k]*1.05+1e-5 for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')}
        for i in ep:
            for k in ('first_mae','gripper_mae'):
                checks[f'ep{i}/{k}']=ep[i][k]<=baseline_ep[i][k]*1.05+1e-5
        checks['augmented_fit']=all(result[k]['chunk_mae']<=baseline[k]['chunk_mae']*1.05+1e-5 for k in kinds[1:])
        eligible=all(checks.values());score=sum(c[k] for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail'))
        row=dict(step=step,loss=float(loss),seconds=time.monotonic()-started,metrics=result,
                 per_episode=ep,eligible=eligible,checks=checks)
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('STEP',step,'first',round(c['first_mae'],5),'chunk',round(c['chunk_mae'],5),
              'gripper',round(c['gripper_mae'],5),'eligible',eligible,flush=True)
        if eligible and score<best:
            best=score;best_step=step
            atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'action_parameterization':MODE,'variant':'bounded_action_head_v1','step':step,
                'bounded_source':str(a.checkpoint),'execution_authorized':False},a.output/'best_NOT_DEPLOYABLE.pt')
            (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
    (a.output/'result.json').write_text(json.dumps(dict(steps_completed=a.steps,best_step=best_step,
        robot_commands_sent=False,execution_authorized=False,physical_success='NOT_EVALUATED'),indent=2))
    print('FINISHED best_step',best_step,flush=True)


if __name__=='__main__':main()
