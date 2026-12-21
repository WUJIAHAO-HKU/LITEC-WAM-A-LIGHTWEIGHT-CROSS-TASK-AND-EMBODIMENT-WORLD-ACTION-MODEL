"""Offline motion-balanced adjacent-history fine-tuning. No hardware imports.

Original follower_goal labels and real future observations only. Cached visual
features use this candidate's frozen CNN, not a stale external encoder cache.
All metrics reuse training demonstrations and are explicitly NOT success rates.
"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import encode_rgb, trainable_groups
from audit_tape_e2e_stress import perturb
from repair_tape_boundaries import precision_loss
from tape_sequence_progress import BODY, progression_losses, progression_metrics
from validate_command_future_feedback import metrics
from train_so101_wam import atomic_save
from tape_prefix_focus import prefix_focus_loss, prefix_focus_metrics, multistep_tail_loss, multistep_tail_metrics
from tape_critical_stages import stage_masks, stage_metrics, critical_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--active-starts', type=Path, help='Reviewed per-episode action-supervision start indices')
    parser.add_argument('--prefix-profile',type=Path,help='Enable targeted steps 2--4 training with these unchanged admission limits')
    parser.add_argument('--multistep',action='store_true',help='Focus steps 2--8 and hard windows; cosine LR; stricter horizon/tail regression gates')
    parser.add_argument('--critical-phases',type=Path,help='Offline-only reviewed coarse phase intervals; never policy inputs')
    parser.add_argument('--startup-preservation',type=float,default=0.,help='Extra recorded-label supervision on a dedicated startup minibatch')
    parser.add_argument('--critical-peak-weight',type=float,default=0.,help='Additional top-four coordinate penalty within each stage window')
    parser.add_argument('--stage-hard-replay',action='store_true',help='Replay explicitly worst real windows per stage, refreshed at evaluation')
    parser.add_argument('--save-diagnostic-last',action='store_true',help='Keep rejected last weights separately; never promote them')
    parser.add_argument('--acceptance-reference',type=Path,help='Evaluate unchanged acceptance gates against an explicit fixed reference checkpoint')
    a = parser.parse_args()
    if a.steps<=0 or a.eval_every<=0 or a.lr<=0 or (a.multistep and not a.prefix_profile):
        parser.error('Positive training budget/lr required; multistep requires prefix-profile')
    if a.critical_phases and not a.multistep:
        parser.error('Critical phase training requires multistep regression gates')
    if not np.isfinite(a.startup_preservation) or a.startup_preservation<0:
        parser.error('Nonnegative finite startup preservation weight required')
    if not 0<=a.critical_peak_weight<=10 or (a.critical_peak_weight and not a.critical_phases):
        parser.error('Peak weight requires critical phases and must be in [0,10]')
    if a.stage_hard_replay and not a.critical_phases:parser.error('Stage replay requires phase masks')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); cv2.setNumThreads(1); torch.manual_seed(2521)
    rng = np.random.default_rng(2521)
    model, pack = load_candidate(a.checkpoint, 'cuda')
    scenes = SavedScenes(); pairs = scenes.pairs['recorded']
    original_window_count=len(pairs); active_starts={}
    if a.active_starts:
        active_starts=json.loads(a.active_starts.read_text())['episodes']
        if set(active_starts)!={ep['recording'] for ep in scenes.data.episodes}:
            raise ValueError('Reviewed start recordings do not match dataset')
        for ep in scenes.data.episodes:
            n=active_starts[ep['recording']]
            if not isinstance(n,int) or not 5<=n<scenes.review['episodes'][ep['recording']]['stop_exclusive']-8:
                raise ValueError('Invalid reviewed active start')
        pairs=[(e,t) for e,t in pairs if t>=active_starts[scenes.data.episodes[e]['recording']]]
    startup_limit={e:active_starts.get(ep['recording'],25)+40 for e,ep in enumerate(scenes.data.episodes)}
    lookup = {tuple(p): k for k, p in enumerate(pairs)}
    adjacent = [(k, lookup[(e, t+1)]) for k, (e, t) in enumerate(pairs) if (e, t+1) in lookup]
    if not adjacent: raise ValueError('No real adjacent histories')
    left, right = torch.tensor(adjacent, device='cuda').T
    max_offset=7 if a.multistep else 3
    hops=torch.tensor([[lookup.get((e,t+d),-1) for d in range(1,max_offset+1)] for e,t in pairs],device='cuda')
    hop_pairs=[(k,lookup[(e,t+d)],d) for k,(e,t) in enumerate(pairs) for d in range(1,max_offset+1)
               if t<startup_limit[e] and (e,t+d) in lookup]
    hop_left,hop_right,hop_offset=torch.tensor(hop_pairs,device='cuda').T
    prefix_limits=None
    if a.prefix_profile:
        prefix_limits=torch.tensor(json.loads(a.prefix_profile.read_text())['goal_step_limit'],device='cuda')
    kinds = ('clean', 'global_dim', 'brighter', 'global_shift', 'wrist_shift')
    cache = {}; state_parts=[]; task_parts=[]; timing_parts=[]; target_parts=[]
    with torch.no_grad():
        for kind in kinds:
            vv=[]; ss=[]
            for start in range(0, len(pairs), 32):
                rgb, state, task, dt, target = scenes.batch(pairs[start:start+32])
                v, sp = encode_rgb(model, rgb if kind=='clean' else perturb(rgb, kind))
                vv.append(v); ss.append(sp.half())
                if kind=='clean':
                    state_parts.append(state);task_parts.append(task);timing_parts.append(dt);target_parts.append(target)
            cache[kind] = (torch.cat(vv), torch.cat(ss))
            print('CACHED', kind, len(pairs), flush=True)
        state, task, timing, target = [torch.cat(x) for x in (state_parts,task_parts,timing_parts,target_parts)]
        # Real future latent labels, generated once by the exact frozen CNN.
        future_maps = []
        for ei, ep in enumerate(scenes.data.episodes):
            stop = scenes.review['episodes'][ep['recording']]['stop_exclusive']
            encoded=[]
            for start in range(0, stop, 32):
                images=[]
                for row in scenes.temporal.rows[ei][start:min(start+32,stop)]:
                    for role in ('global','wrist'):
                        image=cv2.imread(str(scenes.root/ep['recording']/row['images'][ep['mapping'][role]]))
                        if image is None: raise ValueError('Missing real future image')
                        images.append(cv2.cvtColor(cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
                pixels=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2).float()/127.5-1
                mean=model.base.backbone.visual.net(pixels).mean((-2,-1)).reshape(-1,2,model.base.hidden)
                encoded.append(mean)
            future_maps.append(torch.cat(encoded))
        future = torch.stack([future_maps[e][t+1:t+9] for e,t in pairs])
        future_state = torch.stack([scenes.data.episodes[e]['state'][t+1:t+9] for e,t in pairs])
    if not torch.allclose(target[left,1:],target[right,:-1],atol=1e-6,rtol=0):
        raise ValueError('Invalid label alignment')
    stages = stage_masks(pairs,scenes.data.episodes,json.loads(a.critical_phases.read_text()),target) if a.critical_phases else None
    startup_pool=np.array([k for k,(e,t) in enumerate(pairs) if t<startup_limit[e]],dtype=int)
    if a.startup_preservation and not len(startup_pool):raise ValueError('No recorded startup windows')
    stage_hard_pools={};stage_initial_hard={}
    groups = trainable_groups(model, a.lr)
    # Cached CNN is frozen; temporal fusion, spatial/timing adapters, dynamics,
    # router, feedback and action head all remain trainable.
    groups = [g for g in groups if g['name']!='visual']
    model.base.backbone.visual.requires_grad_(False)
    parameters=[p for g in groups for p in g['params']]
    opt=torch.optim.AdamW(groups,weight_decay=0)
    initial_lrs=[g['lr'] for g in opt.param_groups]
    moving=((target[right,0]-target[left,0])[:,BODY].abs()*100).amax(-1)>.5
    pools={}
    for ei in range(len(scenes.data.episodes)):
        ids=np.array([k for k,(l,r) in enumerate(adjacent) if pairs[l][0]==ei],dtype=int)
        pools[ei]=dict(all=ids,moving=ids[moving[ids].cpu().numpy()],
                      start=np.array([k for k in ids if pairs[adjacent[k][0]][1]<startup_limit[ei]],dtype=int))
        pools[ei]['hard']=ids.copy()
    def predict(kind, ids):
        v,sp=cache[kind]
        return model(v[ids],state[ids],task[ids],sp[ids].float(),timing[ids])
    @torch.no_grad()
    def evaluate():
        model.eval(); result={}
        for kind in kinds:
            pred=torch.cat([predict(kind,slice(s,s+64))[0] for s in range(0,len(pairs),64)])
            if not torch.isfinite(pred).all(): raise RuntimeError('Non-finite candidate')
            result[kind]=dict(metrics=metrics(pred,target),progress=progression_metrics(pred,target,left,right))
            if stages is not None: result[kind]['stages']=stage_metrics(pred,target,stages)
            if a.multistep:result[kind]['tail']=multistep_tail_metrics(pred,target)
            if kind=='clean':
                if a.stage_hard_replay:
                    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
                    peak=((pred-target).abs()*scale).amax((1,2))
                    for name,mask in stages.items():
                        stage_ids=mask.nonzero().flatten()
                        if len(stage_ids):
                            worst=stage_ids[peak[stage_ids].topk(min(16,len(stage_ids))).indices].cpu().numpy()
                            if name not in stage_initial_hard:stage_initial_hard[name]=worst.copy()
                            stage_hard_pools[name]=np.unique(np.concatenate((stage_initial_hard[name],worst)))
                if a.multistep:
                    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
                    errors=((pred[:,1:]-target[:,1:]).abs()*scale).mean((1,2)).cpu().numpy()
                    for pool in pools.values():
                        ids=pool['all'];order=np.argsort([errors[adjacent[k][0]] for k in ids])
                        pool['hard']=ids[order[-max(1,len(ids)//4):]]
                result[kind]['episodes']={str(e):metrics(pred[[k for k,(ep,t) in enumerate(pairs) if ep==e]],
                    target[[k for k,(ep,t) in enumerate(pairs) if ep==e]]) for e in pools}
                ids=[k for k,(e,t) in enumerate(pairs) if t<startup_limit[e]]
                result[kind]['startup']=metrics(pred[ids],target[ids])
                if prefix_limits is not None:
                    result[kind]['prefix_focus']=prefix_focus_metrics(pred,target,state,hop_left,hop_right,hop_offset,prefix_limits)
        return result
    initial_fit=evaluate()
    baseline=initial_fit
    if a.acceptance_reference:
        working_model=model
        reference,_=load_candidate(a.acceptance_reference,'cuda')
        source_cnn=working_model.base.backbone.visual.state_dict()
        reference_cnn=reference.base.backbone.visual.state_dict()
        if source_cnn.keys()!=reference_cnn.keys() or not all(torch.equal(v,reference_cnn[k]) for k,v in source_cnn.items()):
            raise ValueError('Acceptance reference must share the exact frozen CNN used for the cached features and labels')
        model=reference
        stage_hard_pools.clear();stage_initial_hard.clear()
        baseline=evaluate()
        model=working_model
        del reference
    scope=dict(source=str(a.checkpoint.resolve()),steps=a.steps,lr=a.lr,batch_adjacent_pairs=16,
        observations_per_clean_batch=32,windows=len(pairs),adjacent_pairs=len(adjacent),
        trainable_parameters=sum(p.numel() for p in parameters),
        frozen='CNN and coordinate codec; other used trainable groups follow tape_e2e.trainable_groups',
        selection=('Equal episodes; 25% moving, 50% active startup, 25% all.' if active_starts else
                   'Equal episodes; 50% moving adjacent pairs, 25% startup, 25% all.')+' No labels altered.',
        original_window_count=original_window_count,active_starts=active_starts,
        excluded_pre_task_windows=original_window_count-len(pairs),
        future_labels='Actual future RGB encoded by current frozen CNN; actual next measured joint states.',
        runtime_changed=False,execution_authorized=False,robot_commands_sent=False,
        scope='Demonstration fit and adjacent-history consistency only; not independent validation or robot success.')
    scope['prefix_focus_enabled']=prefix_limits is not None
    scope['multistep']=a.multistep
    scope['maximum_training_offset']=max_offset
    scope['critical_phase_spec']=json.loads(a.critical_phases.read_text()) if a.critical_phases else None
    scope['critical_loss_weight']=2. if stages is not None else 0.
    scope['startup_preservation_weight']=a.startup_preservation
    scope['additional_startup_windows_per_step']=8 if a.startup_preservation else 0
    scope['critical_peak_weight']=a.critical_peak_weight
    scope['acceptance_reference']=str(a.acceptance_reference.resolve()) if a.acceptance_reference else str(a.checkpoint.resolve())
    scope['stage_hard_replay']=a.stage_hard_replay
    scope['stage_hard_replay_definition']='One additional real window per stage per step, from the union of baseline and current top-16 worst-coordinate windows; labels unchanged.' if a.stage_hard_replay else None
    if a.multistep:
        scope['selection']='Equal episodes; 25% moving, 25% startup, 25% current hard windows, 25% all; no label changes.'
        scope['lr_schedule']='Cosine from requested LR to 20% of requested LR over the fixed budget'
    scope['prefix_teacher']='Detached fresh first step only when closer to recorded truth and <0.75 native error; recorded targets always primary.'
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2))
    (a.output/'baseline.json').write_text(json.dumps(baseline,indent=2))
    (a.output/'initial_fit.json').write_text(json.dumps(initial_fit,indent=2))
    best=float('inf');best_step=None;start_time=time.monotonic()
    for step in range(1,a.steps+1):
        if a.multistep:
            factor=.2+.8*.5*(1+np.cos(np.pi*(step-1)/max(1,a.steps-1)))
            for group,initial_lr in zip(opt.param_groups,initial_lrs):group['lr']=initial_lr*factor
        selected=[]
        for _ in range(16):
            pool=pools[int(rng.integers(len(pools)))]; x=rng.random()
            key=('moving' if x<.25 else 'start' if x<.5 else 'hard' if x<.75 else 'all') if a.multistep else (
                'moving' if x<(.25 if active_starts else .5) else ('start' if x<.75 else 'all'))
            subset=pool[key]
            selected.append(int(rng.choice(subset if len(subset) else pool['all'])))
        ix=torch.as_tensor(selected,device='cuda'); ia,ib=left[ix],right[ix]
        ids=torch.cat((ia,ib)); model.train()
        pred,out=predict('clean',ids)
        sequence=progression_losses(pred[:16],pred[16:],target[ia],target[ib])
        loss=precision_loss(pred,target[ids])+sequence['delta']+.5*sequence['replan']+.25*sequence['overlap']
        if prefix_limits is not None:
            offsets=torch.as_tensor(rng.integers(1,max_offset+1,size=16),device='cuda')
            later=hops[ia,offsets-1]
            offsets=torch.where(later<0,torch.ones_like(offsets),offsets)
            later=hops[ia,offsets-1]
            with torch.no_grad():newer,_=predict('clean',later)
            focused=prefix_focus_loss(pred[:16],newer,target[ia],target[later],offsets,max_offset=max_offset)
            loss=loss+2*focused['supervised']+.5*focused['distill']
        if a.multistep:loss=loss+multistep_tail_loss(pred,target[ids])
        if stages is not None:
            loss=loss+2*critical_loss(pred,target[ids],{k:m[ids] for k,m in stages.items()},peak_weight=a.critical_peak_weight)
        if a.startup_preservation:
            startup_ids=torch.as_tensor(rng.choice(startup_pool,size=8),device='cuda')
            startup_pred,_=predict('clean',startup_ids)
            loss=loss+a.startup_preservation*precision_loss(startup_pred,target[startup_ids])
        if a.stage_hard_replay:
            hard_ids=torch.as_tensor([rng.choice(pool) for pool in stage_hard_pools.values()],device='cuda')
            hard_pred,_=predict('clean',hard_ids)
            hard_masks={k:m[hard_ids] for k,m in stages.items()}
            loss=loss+precision_loss(hard_pred,target[hard_ids])+critical_loss(hard_pred,target[hard_ids],hard_masks,peak_weight=.25)
        kind=kinds[1+int(rng.integers(len(kinds)-1))]
        aug,_=predict(kind,ids[:8]);loss=loss+.25*precision_loss(aug,target[ids[:8]])
        # Ground the updated dynamics in recorded commands, not generated labels.
        v,_=cache['clean']
        observed=model.base.world(v[ids],state[ids],task[ids],target[ids],out['context'])
        world=F.mse_loss(observed['future'],future[ids]); dynamics=F.mse_loss(observed['next_state'],future_state[ids])
        loss=loss+20*world+10*dynamics
        if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);opt.step()
        if step%a.eval_every and step!=a.steps: continue
        result=evaluate(); checks={}
        for kind in kinds:
            checks[kind+'/bounds']=result[kind]['metrics']['violating_chunks']==0
            for key in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail'):
                checks[kind+'/'+key]=result[kind]['metrics'][key]<=baseline[kind]['metrics'][key]*1.05+1e-5
        for ep,values in result['clean']['episodes'].items():
            for key in ('first_mae','chunk_mae','gripper_mae'):
                checks[ep+'/'+key]=values[key]<=baseline['clean']['episodes'][ep][key]*1.05+1e-5
        for key in ('first_mae','chunk_mae'):
            checks['startup/'+key]=result['clean']['startup'][key]<=baseline['clean']['startup'][key]*1.05+1e-5
        for key in ('command_increment_mae','adjacent_first_delta_mae','overlap_mae'):
            checks['progress/'+key]=result['clean']['progress'][key]<=baseline['clean']['progress'][key]*(1.02 if prefix_limits is not None else .95)
        score=sum(result['clean']['progress'][k] for k in ('command_increment_mae','adjacent_first_delta_mae','overlap_mae'))
        if prefix_limits is not None:
            pf=result['clean']['prefix_focus'];bf=baseline['clean']['prefix_focus']
            for key in ('prefix_mae','future_body_mae','disagreement_mae'):
                checks['prefix/'+key]=pf[key]<=bf[key]*.95
            checks['prefix/conflicts']=pf['rejected']<bf['rejected']
            for key in ('first_mae','gripper_mae'):
                checks['preserve/'+key]=result['clean']['metrics'][key]<=baseline['clean']['metrics'][key]*1.01+1e-5
            checks['preserve/startup_first']=result['clean']['startup']['first_mae']<=baseline['clean']['startup']['first_mae']*1.01+1e-5
            score=pf['prefix_mae']+pf['future_body_mae']+pf['disagreement_mae']+pf['rejected']/pf['pairs']
        if a.multistep:
            mt=result['clean']['tail'];bt=baseline['clean']['tail']
            checks['multistep/tail_gain']=mt['tail_mae']<=bt['tail_mae']*.95
            for key in ('tail_p95','tail_p99','tail_max'):
                checks['multistep/'+key]=mt[key]<=bt[key]*1.01+1e-5
            for i,(new,old) in enumerate(zip(mt['per_step_mae'],bt['per_step_mae'])):
                checks['multistep/step_'+str(i+1)]=new<=old*1.01+1e-5
            score=mt['tail_mae']+.25*mt['tail_p95']+.1*mt['tail_p99']+pf['rejected']/pf['pairs']
        if stages is not None:
            for name,m in result['clean']['stages'].items():
                old=baseline['clean']['stages'][name]
                for key in ('first_mae','chunk_mae','gripper_mae','p95','p99','maximum'):
                    checks['stage/'+name+'/'+key]=m[key]<=old[key]*1.01+1e-5
                checks['stage/'+name+'/gain']=m['chunk_mae']<=old['chunk_mae']*.97
            for kind in kinds[1:]:
                for name,m in result[kind]['stages'].items():
                    for key in ('first_mae','chunk_mae','gripper_mae'):
                        checks['stage_stress/'+kind+'/'+name+'/'+key]=m[key]<=baseline[kind]['stages'][name][key]*1.05+1e-5
            score=sum(m['chunk_mae']+.25*m['p95']+.1*m['p99'] for m in result['clean']['stages'].values())/len(stages)
        row=dict(step=step,loss=float(loss.detach()),world_loss=float(world.detach()),
                 state_loss=float(dynamics.detach()),seconds=time.monotonic()-start_time,
                 metrics=result,eligible=all(checks.values()),checks=checks)
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('STEP',step,'loss',round(row['loss'],5),'sequence',round(score,5),'eligible',row['eligible'],flush=True)
        if a.save_diagnostic_last:
            atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'variant':'critical_stages_diagnostic_unselected','step':step,'sequence_source':str(a.checkpoint),
                'execution_authorized':False,'selection_passed':row['eligible']},a.output/'last_DIAGNOSTIC_NOT_DEPLOYABLE.pt')
        if row['eligible'] and score<best:
            best=score;best_step=step
            atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'variant':'critical_stages_v1' if stages is not None else 'multistep_focus_v1' if a.multistep else 'prefix_focus_v1' if prefix_limits is not None else 'adjacent_sequence_progress_v1','step':step,'sequence_source':str(a.checkpoint),
                'execution_authorized':False,'selection_passed':True},a.output/'best_NOT_DEPLOYABLE.pt')
            (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
    (a.output/'result.json').write_text(json.dumps(dict(steps_completed=a.steps,best_step=best_step,
        execution_authorized=False,physical_success='NOT_EVALUATED'),indent=2))
    print('FINISHED',best_step,flush=True)


if __name__=='__main__':main()
