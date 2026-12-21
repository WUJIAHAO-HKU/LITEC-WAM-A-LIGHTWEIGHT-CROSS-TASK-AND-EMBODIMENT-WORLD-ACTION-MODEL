"""Frozen-action-head camera adaptation with measured per-demo retention gates.

Offline only. Calibration boundaries are not task-action or success labels.
No checkpoint is qualified unless all action metrics pass and every supplied
calibration/selection context has zero raw-domain overshoot. Selection contexts
are related stationary captures, NOT independent task trials.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from train_multitask import load_policy
from train_tape_spatial import SpatialData, evaluate
from train_so101_wam import atomic_save
from tape_scene_constraints import UnlabelledSceneConstraints, domain_penalty
from tape_precision_guard import precision_gate, protected_gradients, regression_penalty
from so101_wam import denormalize
from tape_boundary_mining import boundary_excess, real_label_boundary_loss, retained_hard_batch
from tape_branch_protection import (groups_for_views, mask_view_gradients, view_protected_gradients,
                                    project_optimizer_step, isolated_schedule)
from tape_response_protection import ResponseProtector
from tape_joint_augmentation import camera_pools, joint_camera_batch, HardJointReplay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','cache','spatial','original-intervals','expanded-intervals','calibration','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--validation',type=Path,action='append',required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--eval-every',type=int,default=250)
    p.add_argument('--retain-mae',action='store_true',help='Use real-label MAE and explicit per-element regression penalty')
    p.add_argument('--demo-boundary-loss',action='store_true',help='Train raw feasibility also on real demonstration/startup windows; never clip outputs')
    p.add_argument('--warm-start',type=Path,help='Initialize visual adapters from a repair; retention references and baseline remain the original source')
    p.add_argument('--scene-margin',type=float,default=1.,help='Training-only inward margin in native units; actual evaluation limits are unchanged')
    p.add_argument('--hard-boundary-windows',type=int,default=0,help='Separate boundary replay batch size; retain repaired windows to prevent rebound')
    p.add_argument('--audit-full-recordings',action='store_true',help='Also require raw feasibility and precision on all valid windows, including trailing waits')
    p.add_argument('--tail-replay-fraction',type=float,default=0.,help='Small fraction of real trailing windows for action-precision retention, not only boundary supervision')
    p.add_argument('--appearance',type=Path,help='Camera-only augmented real demos; train/dev variants must be disjoint')
    p.add_argument('--appearance-batch',type=int,default=64)
    p.add_argument('--memory-fraction',type=float,default=.2)
    p.add_argument('--branch-isolated-augmentation',action='store_true',help='Route gradients only to the camera changed by each isolated augmentation')
    p.add_argument('--view-retention-weight',type=float,default=0.,help='Anchor each camera response on clean real images, preventing cross-view compensation')
    p.add_argument('--project-adam-step',action='store_true',help='Check actual preconditioned update direction separately for each camera')
    p.add_argument('--protect-clean-responses',action='store_true',help='Constrain first-layer updates to preserve all supplied clean image responses')
    p.add_argument('--protect-scene',type=Path,action='append',default=[],help='Previously safe stationary scene to preserve; never include failing selection scenes')
    p.add_argument('--response-update-radius',type=float,default=.5,help='Parameter-space update radius only; never changes robot joint limits')
    p.add_argument('--joint-camera-augmentation',action='store_true',help='Half of batches combine independently selected TRAIN-only camera transforms')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.steps<=0 or args.batch<=0 or args.eval_every<=0 or not 0<args.lr<=1e-4 or not 0<=args.scene_margin<=5 or not 0<=args.hard_boundary_windows<=128:
        raise ValueError('Invalid bounded optimization configuration')
    if not 0<=args.tail_replay_fraction<=.25 or (args.tail_replay_fraction and not args.audit_full_recordings):
        raise ValueError('Tail replay requires full-recording evaluation and a fraction at most 0.25')
    if not .1<=args.memory_fraction<=.4 or (args.appearance and not 1<=args.appearance_batch<=args.batch):
        raise ValueError('Invalid memory or augmented batch size')
    if (args.branch_isolated_augmentation and not args.appearance) or not 0<=args.view_retention_weight<=1000:
        raise ValueError('Invalid branch-isolated training configuration')
    if args.protect_clean_responses and (args.project_adam_step or args.view_retention_weight or not args.branch_isolated_augmentation):
        raise ValueError('Response protection requires its own source, view-local augmentation, and no redundant soft update protection')
    if not 0<args.response_update_radius<=2 or (args.joint_camera_augmentation and not args.branch_isolated_augmentation):
        raise ValueError('Invalid response radius or joint-camera training configuration')
    if shutil.disk_usage(args.output.parent).free<6*1024**3:raise RuntimeError('Low disk')
    torch.set_num_threads(2);torch.manual_seed(7)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rng=np.random.default_rng(7)
    data=SpatialData(args.cache,args.spatial,appearance=args.appearance,intervals=args.expanded_intervals)
    if args.appearance:
        train_variants=data.appearance['train_variants'];dev_variants=data.appearance['dev_variants']
        if not train_variants or not dev_variants or set(train_variants)&set(dev_variants):
            raise ValueError('Augmentation training/selection overlap')
        check_pairs=[(i,data.c-1) for i in range(len(data.episodes))]
        check_clean=data.batch(check_pairs)
        check_aug=data.appearance_batch(check_pairs,[train_variants[0]]*len(check_pairs))
        if not all(torch.equal(check_clean[k],check_aug[k]) for k in (1,2,3,5)):
            raise ValueError('Augmentation changed real state, task or action labels')
        for j,(i,t) in enumerate(check_pairs):
            if not torch.equal(check_aug[4][j],data.appearance['episodes'][i]['visual'][train_variants[0],t+1:t+data.h+1]):
                raise ValueError('Future visual targets use a different transform')
        del check_clean,check_aug
        if args.joint_camera_augmentation:global_pool,wrist_pool=camera_pools(data.appearance)
    joint_replay=HardJointReplay(256)
    expanded=data.fit_intervals
    tail_pairs=[(i,t) for i,ep in enumerate(data.episodes)
                for t in range(data.fit_bounds(i)[1],len(ep['state'])-data.h)]
    if args.tail_replay_fraction and not tail_pairs:raise ValueError('No real trailing windows to replay')
    original=json.loads(args.original_intervals.read_text())
    assert [x['recording'] for x in original['episodes']]==[x['recording'] for x in expanded['episodes']]
    model,parent=load_policy(args.source)
    model.requires_grad_(False)
    model.spatial_observation_adapter.requires_grad_(True)
    if args.protect_clean_responses:
        model.spatial_observation_adapter.requires_grad_(False)
        for adapter in model.spatial_observation_adapter:adapter[0].weight.requires_grad_(True)
    model.eval()
    parameters=[p for p in model.spatial_observation_adapter.parameters() if p.requires_grad]
    view_groups=groups_for_views(parameters,model.spatial_observation_adapter)
    reference_views=copy.deepcopy(model.spatial_observation_adapter).eval().requires_grad_(False)
    trainable_names={name for name,p in model.named_parameters() if p.requires_grad}
    fixed={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k not in trainable_names}
    opt=torch.optim.Adam(parameters,lr=args.lr)
    calibration=UnlabelledSceneConstraints(args.calibration,reduction='peak',margin_native=args.scene_margin)
    validation=[UnlabelledSceneConstraints(x,reduction='peak') for x in args.validation]
    protector=None
    if args.protect_clean_responses:
        for path in args.protect_scene:
            if UnlabelledSceneConstraints(path).evaluate(model)['domain_violating_chunks']:
                raise ValueError('Cannot freeze an already unsafe stationary response')
        protector=ResponseProtector(model.spatial_observation_adapter,data.maps,args.protect_scene,args.response_update_radius)
        print('PROTECTED_RESPONSE_SPANS',json.dumps(protector.reports),flush=True)
    args.output.mkdir()
    cfg={k:str(v) if isinstance(v,Path) else [str(x) for x in v] if isinstance(v,list) else v for k,v in vars(args).items()}
    cfg.update(trainable='spatial_observation_adapter only',
               trainable_parameters=sum(x.numel() for x in parameters),
               action_head_frozen=True,dynamics_frozen=True,shared_core_frozen=True,
               precision_tolerance_native=1e-4,calibration_has_action_labels=False,
               available_real_tail_windows=len(tail_pairs),
               validation_scope='related static scenes for selection, NOT task-success trials',
               augmentation_scope='Unseen camera-transform combinations on training demos, NOT held-out task trials',
               automatic_deployment=False,robot_commands_sent=False)
    if protector:cfg.update(trainable='spatial adapter first-layer weights only',protected_response_spans=protector.reports)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print('CONFIG',json.dumps(cfg),flush=True)
    # Parent predictions on real observations are retention references, never
    # substitutes for the recorded follower_goal supervision used below.
    references=[]
    with torch.inference_mode():
        for i,ep in enumerate(data.episodes):
            ref=torch.zeros((len(ep['state']),data.h,12),device='cuda')
            pairs=[(i,t) for t in range(data.c-1,len(ep['state'])-data.h)]
            for start in range(0,len(pairs),64):
                group=pairs[start:start+64];v,s,t,a,f,q,sp=data.batch(group)
                ref[[frame for _,frame in group]]=model.flow_prediction(model(v,s,t,spatial=sp))
            references.append(ref)
    def protocols():
        result={}
        definitions=[('original_task_windows',original),('including_real_startup',expanded)]
        if args.audit_full_recordings:definitions.append(('full_recordings',None))
        for label,intervals in definitions:
            data.fit_intervals=intervals
            result[label]=evaluate(model,data)
        data.fit_intervals=expanded
        return result
    baseline=protocols()
    (args.output/'baseline.json').write_text(json.dumps(baseline,indent=2))
    if args.warm_start:
        warm=torch.load(args.warm_start,map_location='cpu',weights_only=False)['model']
        if set(warm)!=set(model.state_dict()):raise ValueError('Warm-start architecture mismatch')
        if not all(torch.equal(warm[k],v) for k,v in fixed.items()):
            raise ValueError('Warm start changes a frozen nonvisual module')
        model.load_state_dict(warm,strict=True)
        del warm
        if protector:
            protector.restore()
            if not precision_gate(baseline,protocols())['passed']:
                raise ValueError('Warm start did not preserve protected original predictions')
    stop=[]
    signal.signal(signal.SIGTERM,lambda *_:stop.append(True))
    signal.signal(signal.SIGINT,lambda *_:stop.append(True))
    qualified_step=None;qualified_score=None;progress_score=None;step=0
    robust_best=None;robust_baseline=None
    hard_pairs=[];hard_priority=[]
    @torch.no_grad()
    def mine_hard_pairs():
        candidates=[]
        for i in range(len(data.episodes)):
            pairs=([(i,t) for t in range(data.c-1,len(data.episodes[i]['state'])-data.h)]
                   if args.audit_full_recordings else data.fit_pairs(i))
            for start in range(0,len(pairs),64):
                group=pairs[start:start+64];v,s,t,a,f,q,sp=data.batch(group)
                prediction=model.flow_prediction(model(v,s,t,spatial=sp))
                severity=boundary_excess(prediction).amax((1,2)).cpu().tolist()
                candidates.extend((score,pair) for score,pair in zip(severity,group) if score>0)
        candidates.sort(key=lambda x:-x[0])
        return [pair for _,pair in candidates]
    def save(name,row):
        content={k:parent[k] for k in ('schema','model_config','rank','tasks','task_manifest','model_variant','spatial_rank')}
        content.update(model=model.state_dict(),step=step,config=cfg,
                       source_checkpoint=str(args.source),physical_task_success='NOT EVALUATED',
                       precision_repair_evaluation=row,
                       precision_repair_training_state={'optimizer':opt.state_dict(),'rng':rng.bit_generator.state,
                                                        'torch_rng':torch.get_rng_state(),'step':step})
        atomic_save(content,args.output/name)
    started=time.monotonic()
    @torch.no_grad()
    def augmentation_metrics():
        if not args.appearance:return None
        data.fit_intervals=None if args.audit_full_recordings else expanded
        groups={str(k):evaluate(model,data,variant=k) for k in dev_variants}
        data.fit_intervals=expanded
        entries=[e for group in groups.values() for e in group.values()]
        return {'groups':groups,'macro_mae':float(np.mean([e['action_mae'] for e in entries])),
                'macro_first_mae':float(np.mean([e['first_mae'] for e in entries])),
                'max_overshoot':max(e['max_domain_overshoot_native'] for e in entries),
                'violating_chunks':sum(e['domain_violating_chunks'] for e in entries),
                'windows':sum(e['windows'] for e in entries)}
    for step in range(args.steps+1):
        if step%args.eval_every==0 or step==args.steps or stop:
            metrics=protocols();gate=precision_gate(baseline,metrics)
            robust=augmentation_metrics()
            if robust is not None and robust_baseline is None:robust_baseline=robust
            model.eval()
            scene=[calibration.evaluate(model),*[x.evaluate(model) for x in validation]]
            scene_over=max(x['max_domain_overshoot_native'] for x in scene)
            demo_over=max(v['max_domain_overshoot_native'] for eps in metrics.values() for v in eps.values())
            macro=float(np.mean([v['action_mae'] for v in metrics['original_task_windows'].values()]))
            # Also preserve the raw-boundary requirement on original task windows.
            original_violations=sum(v['domain_violating_chunks'] for v in metrics['original_task_windows'].values())
            widest_protocol='full_recordings' if args.audit_full_recordings else 'including_real_startup'
            all_violations=sum(v['domain_violating_chunks'] for v in metrics[widest_protocol].values())
            if args.hard_boundary_windows:
                hard_priority=mine_hard_pairs()
                hard_pairs=list(dict.fromkeys([*hard_pairs,*hard_priority]))
            # Startup is part of deployment, so passing the trimmed task region
            # alone cannot qualify a repair with remaining startup violations.
            qualified=gate['passed'] and scene_over==0 and demo_over==0
            if robust is not None:
                qualified=qualified and robust['max_overshoot']==0 and robust['macro_mae']<robust_baseline['macro_mae']
            row={'step':step,'metrics':metrics,'precision_gate':gate,'scene_metrics':scene,
                 'qualified':qualified,'scene_max_overshoot_native':scene_over,
                 'original_task_domain_violations':original_violations,
                 'all_demo_domain_violations':all_violations,'hard_boundary_pairs':hard_pairs,
                 'any_demo_max_overshoot_native':demo_over,'macro_action_mae':macro,
                 'augmentation_selection':robust,
                 'robot_commands_sent':False,'task_success':'NOT EVALUATED'}
            with (args.output/'metrics.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
            save('last.pt',row)
            if robust is not None and (robust_best is None or robust['macro_mae']<robust_best):
                robust_best=robust['macro_mae'];save('robustness_best_NOT_DEPLOYABLE.pt',row)
            score=(len(gate['violations']),scene_over,all_violations,demo_over,macro)
            if progress_score is None or score<progress_score:
                progress_score=score;save('progress_only_NOT_DEPLOYABLE.pt',row)
            if qualified and (qualified_score is None or macro<qualified_score):
                qualified_step=step;qualified_score=macro;save('qualified.pt',row)
            print('EVAL',json.dumps({'step':step,'qualified':qualified,'metric_regressions':len(gate['violations']),
                  'scene_overshoot':scene_over,'original_domain_violations':original_violations,
                  'all_demo_domain_violations':all_violations,'demo_overshoot':demo_over,
                  'augmentation_mae':None if robust is None else robust['macro_mae'],
                  'augmentation_overshoot':None if robust is None else robust['max_overshoot'],
                  'hard_windows':len(hard_pairs),'macro_mae':macro}),flush=True)
            if stop or step==args.steps:break
            if shutil.disk_usage(args.output).free<3*1024**3:raise RuntimeError('Low disk, not convergence')
        # Keep inference-time behavior; no dropout/BN update in any frozen module.
        model.eval()
        pairs=[]
        for i in rng.integers(len(data.episodes),size=args.batch):
            lo,hi=data.fit_bounds(int(i))
            start_fraction=.2 if args.demo_boundary_loss else (.05 if args.retain_mae else .2)
            t=int(rng.integers(lo,min(lo+32,hi))) if rng.random()<start_fraction else int(rng.integers(lo,hi))
            pairs.append((int(i),t))
        if args.tail_replay_fraction:
            n=round(args.batch*args.tail_replay_fraction)
            pairs[:n]=[tail_pairs[int(j)] for j in rng.integers(len(tail_pairs),size=n)]
        v,s,task,a,f,q,sp=data.batch(pairs)
        # cuDNN eval GRU lacks saved input gradients; disable only cuDNN RNN
        # for differentiating this frozen recurrent mapping with respect to inputs.
        with torch.backends.cudnn.flags(enabled=False):
            out=model(v,s,task,spatial=sp);pred=model.flow_prediction(out)
            raw=denormalize(pred);target=denormalize(a)
            teacher=denormalize(torch.stack([references[i][t] for i,t in pairs]))
            world=model.world(v,s,task,a,out['context'])
            if args.retain_mae:
                clean=(F.l1_loss(raw,target)+F.l1_loss(raw[:,0],target[:,0])
                       +2*F.l1_loss(raw[...,[5,11]],target[...,[5,11]])
                       +5*regression_penalty(raw,target,teacher)
                       +10*F.mse_loss(world['future'],f)+F.mse_loss(world['next_state'],q))
            else:
                clean=(F.mse_loss(raw,target)+F.mse_loss(raw[:,0],target[:,0])
                       +.5*F.mse_loss(raw[...,[5,11]],target[...,[5,11]])
                       +.1*F.mse_loss(raw,teacher)+10*F.mse_loss(world['future'],f)
                       +F.mse_loss(world['next_state'],q))
            if args.demo_boundary_loss:
                clean=clean+10000*domain_penalty(pred,reduction='peak',margin_native=.05)
            if args.view_retention_weight:
                # Reference is the immutable source, not the changing clean branch.
                # Compare same-view observations only; no action model-generated labels.
                anchor=raw.new_zeros(())
                for view,adapter in enumerate(model.spatial_observation_adapter):
                    features=sp[:,:,view].flatten(2)
                    with torch.no_grad():desired=reference_views[view](features)
                    anchor=anchor+F.mse_loss(adapter(features),desired)
                clean=clean+args.view_retention_weight*anchor
            cg=torch.autograd.grad(clean,parameters,allow_unused=True)
            # Scene loss is in normalized coordinates while clean action loss
            # is in native units. Restore a comparable scale BEFORE capping.
            auxiliary=10000*calibration.loss(model)
            appearance_gradients=None;augmentation_family='mixed'
            if args.appearance:
                # Same real state/actions, but independently changed cameras.
                # Frozen future-visual targets use the identical transform.
                apairs=[pairs[int(j)] for j in rng.choice(len(pairs),args.appearance_batch,replace=False)]
                choices=train_variants;active_views=(0,1)
                composed=args.joint_camera_augmentation and step%10<5
                if composed:
                    gids=rng.choice(global_pool,len(apairs)).tolist();wids=rng.choice(wrist_pool,len(apairs)).tolist()
                    replay=joint_replay.sample(len(apairs)//4,rng)
                    for j,(i,t,g,w) in enumerate(replay):apairs[j]=(i,t);gids[j]=g;wids[j]=w
                    av,ass,at,aa,af,aq,asp=joint_camera_batch(data,apairs,gids,wids)
                    augmentation_family='independent_joint_cameras'
                elif args.branch_isolated_augmentation:
                    choices,active_views,augmentation_family=isolated_schedule(data.appearance['transforms'],step)
                    av,ass,at,aa,af,aq,asp=data.appearance_batch(apairs,rng.choice(choices,len(apairs)))
                else:av,ass,at,aa,af,aq,asp=data.appearance_batch(apairs,rng.choice(choices,len(apairs)))
                ao=model(av,ass,at,spatial=asp);ap=model.flow_prediction(ao)
                ar=denormalize(ap);atr=denormalize(aa)
                aw=model.world(av,ass,at,aa,ao['context'])
                augmented=(F.l1_loss(ar,atr)+F.l1_loss(ar[:,0],atr[:,0])
                           +2*F.l1_loss(ar[...,[5,11]],atr[...,[5,11]])
                           +10*F.mse_loss(aw['future'],af)+F.mse_loss(aw['next_state'],aq)
                           +10000*domain_penalty(ap,reduction='peak',margin_native=.05))
                if composed:
                    with torch.no_grad():
                        priority=(ar-atr).abs().mean((1,2))+boundary_excess(ap,margin_native=0.).amax((1,2))
                    joint_replay.update(apairs,gids,wids,priority.cpu().tolist())
                if args.branch_isolated_augmentation:
                    appearance_gradients=mask_view_gradients(
                        torch.autograd.grad(augmented,parameters,allow_unused=True),view_groups,active_views)
                else:auxiliary=auxiliary+augmented
            if hard_pairs:
                hard_pairs,hard_batch=retained_hard_batch(hard_pairs,hard_priority,args.hard_boundary_windows,rng)
                hv,hs,ht,ha,hf,hq,hsp=data.batch(hard_batch)
                hp=model.flow_prediction(model(hv,hs,ht,spatial=hsp))
                auxiliary=auxiliary+real_label_boundary_loss(hp,ha)+10000*domain_penalty(hp,reduction='peak',margin_native=.05)
            ag=torch.autograd.grad(auxiliary,parameters,allow_unused=True)
            if appearance_gradients is not None:
                ag=[b if a is None else a if b is None else a+b for a,b in zip(ag,appearance_gradients)]
        if protector:
            gradients=protector.gradients(ag)
            allowed=({j for i in active_views for j in view_groups[i]} if not args.joint_camera_augmentation
                     else set(range(len(parameters))))  # live calibration may require either camera
            gradients=[g if i in allowed else None for i,g in enumerate(gradients)]
            stats={'response_protected':True}
        else:
            gradients,stats=(view_protected_gradients(cg,ag,view_groups) if args.branch_isolated_augmentation
                             else protected_gradients(cg,ag,cap=1.))
        opt.zero_grad(set_to_none=True)
        for parameter,gradient in zip(parameters,gradients):parameter.grad=gradient
        torch.nn.utils.clip_grad_norm_(parameters,5.)
        before=[p.detach().clone() for p in parameters] if args.project_adam_step else None
        opt.step()
        if protector:stats.update(protector.restore())
        if before is not None:stats.update(project_optimizer_step(parameters,before,cg,view_groups))
        if step%100==0:print('TRAIN',json.dumps({'step':step+1,'seconds':time.monotonic()-started,
            'clean':float(clean.detach()),'boundary':float(auxiliary.detach()),
            'augmentation_family':augmentation_family,**stats}),flush=True)
    unchanged=all(torch.equal(v.detach().cpu(),fixed[k]) for k,v in model.state_dict().items() if k in fixed)
    if not unchanged:raise RuntimeError('Frozen module changed')
    (args.output/'completed.json').write_text(json.dumps({'step':step,
        'qualified_step':qualified_step,'all_nonvisual_modules_unchanged':unchanged,
        'stop_reason':'interrupted' if stop else 'bounded_repair_finished_not_convergence',
        'requires_fresh_observation_review':True,'automatic_deployment':False,
        'robot_commands_sent':False,'physical_success':'NOT EVALUATED'},indent=2))


if __name__=='__main__':main()
