"""Fit raw flow-head outputs on saved scenes; never clip actions or deploy."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def boundary_penalty(pred, margin_native=.05):
    scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
    excess = ((pred.abs()-1)*scale+margin_native).relu()
    return excess.square().flatten(1).amax(1).mean()


def precision_loss(pred, target):
    scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
    e = F.smooth_l1_loss(pred*scale,target*scale,beta=.2,reduction='none')
    return e.mean()+2*e[:,0].mean()+e[...,[5,11]].mean()+.5*e[:,1:,9].mean()


def preserve_legal_predictions(pred, reference):
    """Do not distill a teacher's illegal or near-limit proposal as a target."""
    scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
    mask = (reference.abs()*scale < scale-.1).to(pred.dtype)
    e = F.smooth_l1_loss(pred*scale,reference*scale,beta=.2,reduction='none')*mask
    avg = lambda v,m: v.sum()/m.sum().clamp_min(1)
    return (avg(e,mask)+2*avg(e[:,0],mask[:,0])+avg(e[...,[5,11]],mask[...,[5,11]])
            +.5*avg(e[:,1:,9],mask[:,1:,9]))


def capture_variant(rgb, variant):
    """Small image perturbations only; never invent action supervision."""
    if variant=='clean': return rgb
    x=rgb.float().clone()
    if variant in ('dim','bright'):
        x=x*(.9 if variant=='dim' else 1.1)
    else:
        view=0 if variant.startswith('global') else 1
        shift=-1 if variant.endswith('left') else 1
        source=x[:,:,view]
        padded=F.pad(source.flatten(0,1),(1,1,0,0),mode='replicate')
        start=1-shift
        x[:,:,view]=padded[...,start:start+source.shape[-1]].reshape_as(source)
    return x.round().clamp(0,255).to(rgb.dtype)


def main():
    from infer_tape_e2e import load_candidate
    from tape_boundary_audit import SavedScenes, STRESS
    from tape_e2e import forward_rgb
    from audit_tape_e2e_stress import perturb
    from validate_command_future_feedback import metrics
    from train_so101_wam import atomic_save
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--lr',type=float,default=3e-7)
    p.add_argument('--conditions',choices=('recorded','all'),default='all')
    p.add_argument('--capture-inputs',type=Path)
    p.add_argument('--protect-capture-first',type=float,
                   help='Maximum permitted first-action change vs source on unlabelled captures, native units.')
    p.add_argument('--capture-margin',type=float,default=.05)
    p.add_argument('--capture-jitter',action='store_true')
    a = p.parse_args()
    if not 0<=a.capture_margin<=1: raise ValueError('Capture margin must be within 0--1 native units')
    a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2201)
    rng = np.random.default_rng(2201)
    model, pack = load_candidate(a.checkpoint,'cuda')
    scenes = SavedScenes()
    # The context depends on seed-world prediction, not action_flow weights.
    # Cache these exact frozen contexts to train only the original flow head.
    entries = [(profile,'clean',pairs) for profile,pairs in scenes.pairs.items()]
    entries += [('recorded',kind,scenes.pairs['recorded']) for kind in STRESS]
    if a.conditions=='recorded':
        entries = entries[:1]
    conditions, currents, teachers, targets, tags = [], [], [], [], []
    sections, identity_error, cursor = {}, 0., 0
    with torch.no_grad():
        for profile,kind,pairs in entries:
            name = profile if kind=='clean' else kind
            sections[name] = [cursor,cursor+len(pairs)]
            for start in range(0,len(pairs),32):
                rgb,state,task,dt,target = scenes.batch(pairs[start:start+32],profile)
                if kind!='clean':
                    rgb = perturb(rgb,kind)
                pred,out,_ = forward_rgb(model,rgb,state,task,dt)
                reconstructed = model.base.flow_prediction({'condition':out['condition'],'current':out['current']})
                identity_error = max(identity_error,float((pred-reconstructed).abs().max()))
                conditions.append(out['condition'].detach())
                currents.append(out['current'].detach())
                teachers.append(pred.detach())
                targets.append(target)
            tags.extend([(profile,kind,i,t) for i,t in pairs])
            cursor += len(pairs)
            print('CACHED',name,len(pairs),flush=True)
        if a.capture_inputs:
            capture_pack = torch.load(a.capture_inputs,map_location='cpu',weights_only=False)
            if capture_pack.get('has_action_labels') is not False:
                raise ValueError('Capture inputs must explicitly have no action labels')
            variants=('clean','dim','bright','global_left','global_right','wrist_left','wrist_right') if a.capture_jitter else ('clean',)
            for capture,variant in [(c,v) for c in capture_pack['captures'] for v in variants]:
                name = 'shadow/'+Path(capture['capture']).name+'/'+variant
                count = len(capture['frames'])
                sections[name] = [cursor,cursor+count]
                for start in range(0,count,32):
                    rgb,state,dt = [capture[k][start:start+32].cuda() for k in ('rgb','state','timing')]
                    rgb=capture_variant(rgb,variant)
                    pred,out,_ = forward_rgb(model,rgb,state,torch.ones(len(rgb),device='cuda',dtype=torch.long),dt)
                    conditions.append(out['condition'].detach())
                    currents.append(out['current'].detach())
                    teachers.append(pred.detach())
                    # Input-only scenes: this is prediction preservation, NOT
                    # demonstrated action supervision or inferred success.
                    targets.append(pred.detach())
                tags.extend([('shadow',name,0,t) for t in capture['frames']])
                cursor += count
                print('CACHED_UNLABELLED',name,count,flush=True)
    if identity_error>1e-7:
        raise ValueError('Cached context does not reproduce original output')
    context,current,teacher,target = [torch.cat(x) for x in (conditions,currents,teachers,targets)]
    labelled = torch.tensor([tag[0]!='shadow' for tag in tags],device='cuda')
    shadow_ids=(~labelled).nonzero().flatten()
    model.base.action_flow.requires_grad_(True)
    params = list(model.base.action_flow.parameters())
    optimizer = torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    scale = teacher.new_tensor([100]*5+[50]+[100]*5+[50])
    excess = ((teacher.abs()-1)*scale).flatten(1).amax(1)
    hard = excess>0 if (excess>0).any() else excess>-.1
    hard_ids = hard.nonzero().flatten().cpu().numpy()
    clean_end = sections['recorded'][1]
    clean_ids = np.arange(clean_end)
    all_ids = np.arange(len(tags))
    baseline = {name:metrics(teacher[s:e],target[s:e]) for name,(s,e) in sections.items()}
    scope = dict(source=str(a.checkpoint),schema='tape_boundary_repair_v1',
                 trained_component='base.action_flow only; same architecture, no action clipping or extra inference module',
                 trainable_parameters=sum(x.numel() for x in params),steps=a.steps,lr=a.lr,conditions=a.conditions,
                 context_cache_identity_error=identity_error,windows=len(tags),baseline=baseline,
                 unlabelled_capture_file=str(a.capture_inputs),
                 protect_capture_first_native=a.protect_capture_first,
                 capture_margin_native=a.capture_margin,capture_jitter=a.capture_jitter,
                 shadow_metric_note='For shadow sections MAE is change from source model proposal, NOT error against ground truth. Only physical-domain constraint and preservation are trained.',
                 metric_role='TRAINING_FIT_ONLY_NOT_VALIDATION',execution_authorized=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2))
    best_key = (10**9,float('inf'),float('inf'))
    baseline_clean = baseline['recorded']
    started = time.monotonic()
    for step in range(1,a.steps+1):
        # Fixed 50% original scene replay; 25% all conditions; 25% near-boundary.
        ids = np.concatenate([rng.choice(clean_ids,32),rng.choice(all_ids,16),rng.choice(hard_ids,16)])
        idx = torch.as_tensor(ids,device='cuda')
        pred = model.base.flow_prediction({'condition':context[idx],'current':current[idx]})
        # Clean precision is protected explicitly; perturbation targets remain
        # the original unmodified demonstrated commands, not clipped outputs.
        loss = (precision_loss(pred[:32],target[idx[:32]])
                +20*preserve_legal_predictions(pred[:32],teacher[idx[:32]])
                +.2*(precision_loss(pred[32:][labelled[idx[32:]]],target[idx[32:]][labelled[idx[32:]]])
                      if labelled[idx[32:]].any() else pred.sum()*0)
                +2*preserve_legal_predictions(pred[32:],teacher[idx[32:]])
                +20*boundary_penalty(pred))
        if (~labelled[idx]).any():
            loss+=20*boundary_penalty(pred[~labelled[idx]],a.capture_margin)
        if a.protect_capture_first is not None and (~labelled[idx]).any():
            shadow=(~labelled[idx])
            first_change=(pred[shadow,0]-teacher[idx[shadow],0]).abs()*scale
            loss+=100*(first_change-a.protect_capture_first*.5).relu().square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        if step%50==0 or step==a.steps:
            with torch.no_grad():
                predictions = torch.cat([model.base.flow_prediction({'condition':context[s:s+128],'current':current[s:s+128]})
                                         for s in range(0,len(tags),128)])
                result = {name:metrics(predictions[s:e],target[s:e]) for name,(s,e) in sections.items()}
                excess = ((predictions.abs()-1)*scale).flatten(1).amax(1)
                hard = excess>0 if (excess>0).any() else excess>-.1
                hard_ids = hard.nonzero().flatten().cpu().numpy()
                if not len(hard_ids):
                    hard_ids = all_ids
            c = result['recorded']
            checks = {k:c[k]<=baseline_clean[k]*1.05+1e-5
                      for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')}
            checks['perturbation_precision'] = all(result[n]['chunk_mae']<=baseline[n]['chunk_mae']*1.05 for n in STRESS if n in result)
            margin_excess=float((((predictions[shadow_ids].abs()-1)*scale+a.capture_margin).relu()).max()) if len(shadow_ids) else 0.
            if a.protect_capture_first is not None:
                if not len(shadow_ids):
                    raise ValueError('First-step protection requires unlabelled captures')
                first_change=float(((predictions[shadow_ids,0]-teacher[shadow_ids,0]).abs()*scale).max())
                checks['capture_first_step_max_change']=first_change<=a.protect_capture_first
            else:
                first_change=None
            key = (sum(r['violating_chunks'] for r in result.values()),margin_excess,
                   sum(c[k] for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')))
            row = dict(step=step,loss=float(loss),elapsed_seconds=time.monotonic()-started,metrics=result,checks=checks,
                       total_violating_chunks=key[0],eligible=all(checks.values()))
            row['capture_first_step_max_change_native']=first_change
            row['capture_margin_shortfall_native']=margin_excess
            with (a.output/'progress.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            print('STEP',step,'violations',key[0],'recorded',c['violating_chunks'],'precision',
                  [round(c[k],5) for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')],
                  'eligible',all(checks.values()),flush=True)
            if all(checks.values()) and key<best_key:
                best_key = key
                candidate = {**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                             'variant':'joint_world_boundary_repair','step':step,'boundary_source':str(a.checkpoint),
                             'metrics':result,'metric_role':'TRAINING_FIT_ONLY_NOT_VALIDATION','execution_authorized':False}
                atomic_save(candidate,a.output/'best_NOT_DEPLOYABLE.pt')
                (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
            if key[0]==0 and all(checks.values()) and margin_excess<=.01:
                break
    (a.output/'result.json').write_text(json.dumps(dict(best_key=best_key,steps_completed=step,
          robot_commands_sent=False,execution_authorized=False,scope='Training/replayed observation fit ONLY'),indent=2))


if __name__=='__main__':
    main()
