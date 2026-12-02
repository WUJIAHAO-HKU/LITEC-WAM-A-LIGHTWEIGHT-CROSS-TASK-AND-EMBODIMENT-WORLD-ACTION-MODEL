"""Train a small spatial adapter on real tape-in demos; no scene labels or robot I/O."""
import argparse
import json
import signal
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from multitask_data import RealDataset
from spatial_tape_wam import SpatialTapeWAM
from so101_wam import denormalize
from train_multitask import load_policy
from train_tape_episodes import episode_pairs
from train_so101_wam import atomic_save
from tape_precision_state import capture_rng, restore_rng


class SpatialData(RealDataset):
    def __init__(self, cache, spatial, appearance=None, intervals=None):
        super().__init__(cache)
        extra=torch.load(spatial,map_location='cpu',weights_only=False)
        if extra['schema']!='tape_spatial_centered_v1' or extra['source_cache']!=str(cache):
            raise ValueError('Unexpected spatial feature source')
        if [x['recording'] for x in extra['episodes']]!=[x['recording'] for x in self.episodes]:
            raise ValueError('Episode order mismatch')
        self.maps=[x['spatial'].cuda() for x in extra['episodes']]
        self.fit_intervals=None
        if intervals is not None:
            selection=json.loads(Path(intervals).read_text())
            if selection['schema']!='tape_idle_intervals_v1' or selection['status']!='accepted_for_control_training_not_new_success_results':
                raise ValueError('Intervals not visually reviewed')
            selected=selection['episodes']
            if [x['recording'] for x in selected]!=[x['recording'] for x in self.episodes]:
                raise ValueError('Interval episode mismatch')
            for ep,entry in zip(self.episodes,selected):
                if entry['total_frames']!=len(ep['state']) or not self.c-1<=entry['start_frame_inclusive']<entry['stop_frame_exclusive']<=len(ep['state'])-self.h:
                    raise ValueError('Invalid interval: causal histories and future labels must exist')
            self.fit_intervals=selection
        self.appearance=None
        if appearance is not None:
            aug=torch.load(appearance,map_location='cpu',weights_only=False)
            if aug['schema']!='tape_appearance_spatial_v1' or aug['source_cache']!=str(cache):
                raise ValueError('Appearance source mismatch')
            if [x['recording'] for x in aug['episodes']]!=[x['recording'] for x in self.episodes]:
                raise ValueError('Appearance episode order mismatch')
            self.appearance=aug
            for ep in aug['episodes']:
                ep['visual']=ep['visual'].cuda()
                ep['spatial']=ep['spatial'].cuda()

    def batch(self,pairs):
        return (*super().batch(pairs),torch.stack([self.maps[i][t-self.c+1:t+1] for i,t in pairs]).float())

    def appearance_batch(self,pairs,variants):
        if self.appearance is None: raise ValueError('Appearance cache not loaded')
        v,s,task,a,f,q,sp=self.batch(pairs)
        for j,((i,t),variant) in enumerate(zip(pairs,variants)):
            if variant<0: continue
            ep=self.appearance['episodes'][i]
            v[j]=ep['visual'][variant,t-self.c+1:t+1]
            f[j]=ep['visual'][variant,t+1:t+self.h+1]
            sp[j]=ep['spatial'][variant,t-self.c+1:t+1].float()
        return v,s,task,a,f,q,sp

    def fit_bounds(self,i):
        if self.fit_intervals is None:return self.c-1,len(self.episodes[i]['state'])-self.h
        entry=self.fit_intervals['episodes'][i]
        return entry['start_frame_inclusive'],entry['stop_frame_exclusive']

    def fit_pairs(self,i):
        lo,hi=self.fit_bounds(i)
        return [(i,t) for t in range(lo,hi)]


@torch.no_grad()
def evaluate(model,data,variant=None):
    model.eval();result={}
    for i,ep in enumerate(data.episodes):
        pairs=data.fit_pairs(i);errors=[];moving=[];overshoots=[];hold=[];world_errors=[];state_errors=[]
        for start in range(0,len(pairs),64):
            group=pairs[start:start+64]
            v,s,t,a,f,q,sp=(data.batch(group) if variant is None else data.appearance_batch(group,[variant]*len(group)))
            out=model(v,s,t,spatial=sp)
            pred=model.flow_prediction(out)
            observed=model.world(v,s,t,a,out['context'])
            world_errors.append((observed['future']-f).square().flatten(1).mean(1).cpu())
            state_errors.append((observed['next_state']-q).square().flatten(1).mean(1).cpu())
            error=(denormalize(pred)-denormalize(a)).abs()
            errors.append(error.cpu())
            still=(denormalize(a)-denormalize(s[:,-1,None])).abs()
            hold.append(still.cpu())
            active=still.amax((1,2))>3
            if active.any():moving.append(error[active].flatten().cpu())
            scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
            overshoots.append((torch.relu(pred.abs()-1)*scale).amax((1,2)).cpu())
        e=torch.cat(errors);o=torch.cat(overshoots)
        result[ep['recording']]={'action_mae':e.mean().item(),'first_mae':e[:,0].mean().item(),
            'world_latent_mse':float(torch.cat(world_errors).mean()),
            'next_state_mse':float(torch.cat(state_errors).mean()),
            'gripper_mae':e[...,[5,11]].mean().item(),'moving_window_mae':torch.cat(moving).mean().item(),
            'hold_position_mae':torch.cat(hold).mean().item(),'domain_rejected_chunks':int((o>2).sum()),
            'domain_violating_chunks':int((o>0).sum()),
            'max_domain_overshoot_native':float(o.max()),'windows':len(pairs)}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','spatial','resume','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--eval-every',type=int,default=500)
    p.add_argument('--appearance',type=Path)
    p.add_argument('--start-fraction',type=float,default=0.)
    p.add_argument('--intervals',type=Path)
    p.add_argument('--scene-cache',type=Path)
    p.add_argument('--scene-weight',type=float,default=1000.)
    p.add_argument('--scene-reduction',choices=('mean','peak'),default='mean')
    p.add_argument('--scene-margin-native',type=float,default=0.)
    p.add_argument('--domain-peak-weight',type=float,default=0.)
    p.add_argument('--strict-domain-selection',action='store_true')
    p.add_argument('--spatial-lr',type=float,default=1e-4)
    p.add_argument('--memory-fraction',type=float,default=.35)
    p.add_argument('--until-converged',action='store_true',help='Continue until measured fitting plateau, not a fixed update count')
    p.add_argument('--convergence-window',type=int,default=8)
    p.add_argument('--warm-start',action='store_true',help='Explicit new objective/sampling run; reset optimizer, preserve source checkpoint')
    p.add_argument('--balanced-augmentation',action='store_true',help='Paired clean/augmented objectives; cap augmented gradient per parameter group')
    args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(0)
    if not .1<=args.memory_fraction<=.35:raise ValueError('Invalid GPU allocator fraction')
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not 0<=args.start_fraction<=.4: raise ValueError('Invalid start fraction')
    if not 0<=args.scene_margin_native<=1 or not 0<=args.domain_peak_weight<=1000 or not 0<args.spatial_lr<=1e-3:
        raise ValueError('Invalid boundary refinement configuration')
    data=SpatialData(args.cache,args.spatial,args.appearance,args.intervals)
    if args.balanced_augmentation and data.appearance is None:
        raise ValueError('Balanced augmentation requires an explicit augmentation cache')
    scene=None
    if args.scene_cache:
        if args.scene_weight<=0:raise ValueError('Scene penalty must be positive')
        from tape_scene_constraints import UnlabelledSceneConstraints
        scene=UnlabelledSceneConstraints(args.scene_cache,reduction=args.scene_reduction,margin_native=args.scene_margin_native)
    parent_model,parent=load_policy(args.resume)
    model=parent_model
    resume=None if args.warm_start else parent.get('spatial_training_state')
    if not isinstance(model,SpatialTapeWAM):
        model=SpatialTapeWAM(parent_model.backbone,parent['rank'],parent['tasks']).cuda()
        incompat=model.load_state_dict(parent_model.state_dict(),strict=False)
        if incompat.unexpected_keys or any(not k.startswith('spatial_observation_adapter.') for k in incompat.missing_keys):
            raise ValueError('Unexpected warm-start missing keys')
        # The zero-initialized adapter must reproduce the original policy.
        v,s,t,a,f,q,sp=data.batch([(i,data.c-1) for i in range(min(3,len(data.episodes)))])
        model.eval();parent_model.eval()
        with torch.no_grad():
            diff=(model.flow_prediction(model(v,s,t,spatial=sp))-parent_model.flow_prediction(parent_model(v,s,t))).abs().max().item()
        if diff>1e-6:raise RuntimeError(f'Parent output changed before training: {diff}')
        print('ZERO_ADAPTER_PARITY '+str(diff),flush=True)
    elif resume is None and not args.warm_start:
        raise ValueError('Spatial checkpoint lacks full training state')
    core={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()}
    spatial_params=list(model.spatial_observation_adapter.parameters())
    spatial_ids={id(v) for v in spatial_params}
    old=[v for v in model.parameters() if v.requires_grad and id(v) not in spatial_ids]
    opt=torch.optim.AdamW([{'params':old,'lr':3e-6},{'params':spatial_params,'lr':args.spatial_lr}],weight_decay=1e-5)
    rng=np.random.default_rng(0);step=0;best=None;best_step=0
    latest=None
    sampled_episode_counts=[0]*len(data.episodes)
    if resume:
        for key,default in [('scene_reduction','mean'),('scene_margin_native',0.),('domain_peak_weight',0.),
                            ('strict_domain_selection',False),('spatial_lr',1e-4)]:
            if resume.get(key,default)!=getattr(args,key):raise ValueError('Resume boundary configuration changed: '+key)
        if resume['batch']!=args.batch or resume['eval_every']!=args.eval_every:
            raise ValueError('Exact continuation requires matching batch/evaluation interval')
        if resume['cache']!=str(args.cache) or resume['spatial']!=str(args.spatial):
            raise ValueError('Training cache changed')
        if resume.get('appearance')!=(str(args.appearance) if args.appearance else None) or resume.get('start_fraction',0.)!=args.start_fraction:
            raise ValueError('Resume sampling/appearance changed')
        if resume.get('fit_intervals')!=data.fit_intervals:
            raise ValueError('Resume training intervals changed')
        if resume.get('balanced_augmentation',False)!=args.balanced_augmentation:
            raise ValueError('Resume domain-gradient method changed')
        if resume.get('scene_cache')!=(str(args.scene_cache) if args.scene_cache else None) or (scene and resume.get('scene_weight')!=args.scene_weight):
            raise ValueError('Resume scene constraint objective changed')
        opt.load_state_dict(resume['optimizer']);restore_rng(resume['rng'],rng)
        step=resume['step'];best=tuple(resume['best']);best_step=resume['best_step'];latest=resume['metrics']
        sampled_episode_counts=resume.get('sampled_episode_counts',sampled_episode_counts)
        if len(sampled_episode_counts)!=len(data.episodes):raise ValueError('Episode sampling counter mismatch')
    if step>=args.steps and not args.until_converged:raise ValueError('Budget must exceed checkpoint step')
    tracker=None;convergence=None;resource_stop=False
    if args.until_converged:
        from tape_convergence import ConvergenceTracker
        previous_tracker=resume.get('convergence_tracker') if resume else None
        tracker=ConvergenceTracker(args.convergence_window,previous_tracker)
        if tracker.converged:raise ValueError('This checkpoint already met the fitting plateau criterion')
        if previous_tracker is None:
            # Explicit refinement transition: preserve Adam moments/RNG and
            # weights, lower both LRs once rather than restarting the optimizer.
            for group in opt.param_groups:group['lr']/=3.
    fit_best=resume.get('fit_best') if resume else None
    fit_best_step=resume.get('fit_best_step',0) if resume else 0
    args.output.mkdir(exist_ok=False)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg.update(counts=model.counts(),spatial_parameters=sum(v.numel() for v in spatial_params),
        training_recordings=[ep['recording'] for ep in data.episodes],
        original_model_unchanged_on_initialization=True,frozen_world_targets=True,
        scene_inputs_used_as_training_labels=False,robot_commands_sent=False,fit_intervals=data.fit_intervals,
        unlabelled_feasibility_calibration=scene.provenance if scene else None,
        optimizer_reset_for_new_objective=args.warm_start)
    cfg['initial_optimizer_lrs']=[g['lr'] for g in opt.param_groups]
    cfg['stopping_scope']='Per-demonstration fitting plateau, NOT real-world success or zero boundary violations'
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print('CONFIG '+json.dumps(cfg),flush=True)
    if resume:
        old_best=args.resume.parent/'best.pt'
        if not old_best.exists():raise ValueError('Keep the best checkpoint beside the resumed checkpoint')
        atomic_save(torch.load(old_best,map_location='cpu',weights_only=False),args.output/'best.pt')
        old_fit=args.resume.parent/'best_fit.pt'
        if fit_best is not None:
            if not old_fit.exists():raise ValueError('Missing preserved best-fit checkpoint')
            atomic_save(torch.load(old_fit,map_location='cpu',weights_only=False),args.output/'best_fit.pt')
    stop=[]
    signal.signal(signal.SIGTERM,lambda *_:stop.append(True))
    signal.signal(signal.SIGINT,lambda *_:stop.append(True))
    started=time.monotonic()
    important=[]
    for i,ep in enumerate(data.episodes):
        frames=[]
        for _,t in data.fit_pairs(i):
            delta=(denormalize(ep['action'][t:t+data.h])-denormalize(ep['state'][t])).abs()
            if delta[:,[5,11]].max()>2 or delta[0].max()>2:frames.append(t)
        important.append(frames)
    def save(path):
        content={k:parent[k] for k in ('schema','model_config','rank','tasks')}
        content['task_manifest']=data.payload['manifest']
        content.update(model_variant=model.model_variant,spatial_rank=model.spatial_rank,model=model.state_dict(),
            step=step,config=cfg,physical_task_success='NOT EVALUATED',train_metrics=latest,
            spatial_training_state={'step':step,'optimizer':opt.state_dict(),'rng':capture_rng(rng),
                'best':best,'best_step':best_step,'metrics':latest,'batch':args.batch,
                'eval_every':args.eval_every,'cache':str(args.cache),'spatial':str(args.spatial),
                'appearance':str(args.appearance) if args.appearance else None,'start_fraction':args.start_fraction,
                'fit_intervals':data.fit_intervals,'scene_cache':str(args.scene_cache) if args.scene_cache else None,
                'scene_weight':args.scene_weight})
        content['spatial_training_state']['balanced_augmentation']=args.balanced_augmentation
        content['spatial_training_state']['sampled_episode_counts']=list(sampled_episode_counts)
        content['spatial_training_state']['convergence_tracker']=tracker.state_dict() if tracker else None
        content['spatial_training_state']['fit_best']=fit_best
        content['spatial_training_state']['fit_best_step']=fit_best_step
        for key in ('scene_reduction','scene_margin_native','domain_peak_weight','strict_domain_selection','spatial_lr'):
            content['spatial_training_state'][key]=getattr(args,key)
        atomic_save(content,path)
    while args.until_converged or step<=args.steps:
        if step%args.eval_every==0 or (not args.until_converged and step==args.steps):
            latest=evaluate(model,data);rows=list(latest.values())
            appearance_metrics={}
            if data.appearance is not None:
                for variant in data.appearance['dev_variants']:
                    appearance_metrics[str(variant)]=evaluate(model,data,variant)
                rows=rows+[r for by_episode in appearance_metrics.values() for r in by_episode.values()]
            domain_key='domain_violating_chunks' if args.strict_domain_selection else 'domain_rejected_chunks'
            score=(sum(r[domain_key] for r in rows),float(np.mean([r['first_mae']+.5*r['gripper_mae']+.5*r['moving_window_mae'] for r in rows])))
            scene_metrics=scene.evaluate(model) if scene else None
            if scene:
                score=(score[0]+scene_metrics[domain_key],score[1])
            row={'step':step,'score':score,'metrics':latest,'appearance_dev_metrics':appearance_metrics,
                 'evaluation_scope':'same demonstrated trajectories; appearance variants are not independent real-world trials',
                 'leading_and_trailing_idle_excluded':data.fit_intervals is not None,
                 'unlabelled_calibration_metrics':scene_metrics}
            if tracker:
                convergence=tracker.observe(row)
                if convergence['action']=='reduce_lr':
                    for group in opt.param_groups:group['lr']*=.5
                row['convergence']=convergence
                row['optimizer_lrs']=[g['lr'] for g in opt.param_groups]
            with (args.output/'metrics.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
            if best is None or score<best:best=score;best_step=step;save(args.output/'best.pt')
            if fit_best is None or score[1]<fit_best:
                fit_best=score[1];fit_best_step=step;save(args.output/'best_fit.pt')
            save(args.output/'last.pt');print('FIT '+json.dumps(row),flush=True)
            if shutil.disk_usage(args.output).free<3*1024**3:
                resource_stop=True;print('RESOURCE_STOP: low disk, not convergence',flush=True)
        if (not args.until_converged and step==args.steps) or stop or resource_stop or (tracker and tracker.converged):break
        model.train();pairs=[]
        for i in rng.choice(len(data.episodes),args.batch):
            sampled_episode_counts[int(i)]+=1
            lo,hi=data.fit_bounds(int(i))
            if args.start_fraction and rng.random()<args.start_fraction:
                # More real start frames, NOT synthetic stationary live-scene labels.
                t=int(rng.integers(lo,min(lo+32,hi)))
            else:
                t=int(rng.choice(important[i])) if important[i] and rng.random()<.5 else int(rng.integers(lo,hi))
            pairs.append((int(i),t))
        opt.zero_grad(set_to_none=True)
        if data.appearance is None or args.balanced_augmentation:
            batch=data.batch(pairs)
        else:
            variants=[int(rng.choice(data.appearance['train_variants'])) if rng.random()<.5 else -1 for _ in pairs]
            batch=data.appearance_batch(pairs,variants)
        losses=model.objective(*batch,domain_peak_weight=args.domain_peak_weight)
        if scene:
            losses['unlabelled_domain']=scene.loss(model)
            losses['total']=losses['total']+args.scene_weight*losses['unlabelled_domain']
        if not torch.isfinite(losses['total']):raise RuntimeError('Nonfinite loss')
        if args.balanced_augmentation:
            from tape_domain_gradients import balanced_gradients
            parameters=old+spatial_params
            clean_grad=torch.autograd.grad(losses['total'],parameters,allow_unused=True)
            variants=[int(rng.choice(data.appearance['train_variants'])) for _ in pairs]
            augmented=model.objective(*data.appearance_batch(pairs,variants),domain_peak_weight=args.domain_peak_weight)
            if not torch.isfinite(augmented['total']):raise RuntimeError('Nonfinite augmentation loss')
            aug_grad=torch.autograd.grad(augmented['total'],parameters,allow_unused=True)
            grads,statistics=balanced_gradients(clean_grad,aug_grad,
                ['other']*len(old)+['spatial']*len(spatial_params))
            for parameter,gradient in zip(parameters,grads):parameter.grad=gradient
            losses['augmentation_total']=augmented['total'].detach()
            for group,stats in statistics.items():
                losses['augmentation_scale_'+group]=losses['total'].new_tensor(stats['augmentation_scale'])
        else:
            losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(old+spatial_params,5);opt.step();step+=1
        if step==1 or step%250==0:print('TRAIN '+json.dumps({'step':step,'seconds':time.monotonic()-started,
            'sampled_episode_counts':sampled_episode_counts,**{k:float(v.detach()) for k,v in losses.items()}}),flush=True)
    if not all(torch.equal(v.cpu(),core[k]) for k,v in model.backbone.state_dict().items()):raise RuntimeError('Frozen core changed')
    save(args.output/'last.pt')
    (args.output/'completed.json').write_text(json.dumps({'step':step,'best_step':best_step,'best_score':best,
        'stop_reason':'interrupted' if stop else 'low_disk_not_converged' if resource_stop else 'demonstrated_fit_converged' if tracker and tracker.converged else 'fixed_budget_pilot_complete_not_convergence',
        'convergence':convergence,'fit_best':fit_best,'fit_best_step':fit_best_step,
        'core_unchanged':True,'sampled_episode_counts':sampled_episode_counts,
        'robot_commands_sent':False,'real_world_success':'NOT EVALUATED'},indent=2))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
