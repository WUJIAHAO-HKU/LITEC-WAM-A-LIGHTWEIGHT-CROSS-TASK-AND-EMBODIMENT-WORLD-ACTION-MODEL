"""Global-view shift tolerance using existing labelled demonstrations only.

No current-scene observations enter training or checkpoint selection. Pixel
translations model modest framing changes, not arbitrary 3D camera relocation.
"""
import argparse
import copy
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import forward_rgb,encode_rgb
from global_view_shift import shift_global
from repair_tape_boundaries import boundary_penalty,precision_loss,preserve_legal_predictions
from validate_command_future_feedback import metrics
from train_so101_wam import atomic_save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--lr',type=float,default=1e-6)
    p.add_argument('--initialize',type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2213)
    rng=np.random.default_rng(2213)
    model,pack=load_candidate(a.checkpoint,'cuda')
    teacher=copy.deepcopy(model).eval().requires_grad_(False)
    scenes=SavedScenes()
    pairs=scenes.pairs['recorded']
    # Preload RGB/history once; source image labels are unchanged.
    blocks=[scenes.batch(pairs[s:s+32]) for s in range(0,len(pairs),32)]
    rgb,state,task,dt,target=[torch.cat([b[k] for b in blocks]) for k in range(5)]
    with torch.no_grad():
        reference=torch.cat([forward_rgb(teacher,rgb[s:s+32],state[s:s+32],task[s:s+32],dt[s:s+32])[0]
                             for s in range(0,len(pairs),32)])
        teacher_visual=torch.cat([encode_rgb(teacher,rgb[s:s+32])[0] for s in range(0,len(pairs),32)])
    model.base.backbone.visual.requires_grad_(True)
    model.base.spatial_observation_adapter[0].requires_grad_(True)
    groups=[dict(params=list(model.base.backbone.visual.parameters()),lr=a.lr,name='shared_visual_encoder'),
            dict(params=list(model.base.spatial_observation_adapter[0].parameters()),lr=a.lr,name='global_spatial_adapter')]
    parameters=[p for g in groups for p in g['params']]
    optimizer=torch.optim.AdamW(groups,weight_decay=0)
    # Balanced deterministic diagnostic subset, chosen without model error.
    subset=[]
    buckets={}
    for i in range(len(scenes.data.episodes)):
        ids=[j for j,(ep,t) in enumerate(pairs) if ep==i]
        buckets[i]=ids
        subset.extend([ids[k] for k in np.linspace(0,len(ids)-1,32,dtype=int)])
    subset=torch.tensor(subset,device='cuda')
    scale=state.new_tensor([100]*5+[50]+[100]*5+[50])

    @torch.no_grad()
    def evaluate(full_shifts=False):
        model.eval()
        pred=torch.cat([forward_rgb(model,rgb[s:s+32],state[s:s+32],task[s:s+32],dt[s:s+32])[0]
                        for s in range(0,len(pairs),32)])
        clean=metrics(pred,target)
        clean['windows']=len(pairs)
        clean['episodes']={scenes.data.episodes[i]['recording']:metrics(pred[ids],target[ids]) for i,ids in buckets.items()}
        selected=torch.arange(len(pairs),device='cuda') if full_shifts else subset
        shifts={}
        for dx in (-6,-4,-2,2,4,6):
            pp=[]
            for start in range(0,len(selected),32):
                ids=selected[start:start+32]
                pp.append(forward_rgb(model,shift_global(rgb[ids],dx),state[ids],task[ids],dt[ids])[0])
            pp=torch.cat(pp)
            result=metrics(pp,target[selected])
            result.update(windows=len(selected),change_from_clean_mae=float(((pp-pred[selected]).abs()*scale).mean()))
            shifts[str(dx)]=result
        return dict(clean=clean,shifts=shifts)

    baseline=evaluate()
    if a.initialize:
        warm=torch.load(a.initialize,map_location='cpu',weights_only=False)
        if warm.get('schema')!='tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE' or warm.get('execution_authorized') is not False:
            raise ValueError('Invalid offline warm start')
        model.load_state_dict(warm['model'],strict=True)
    score=lambda r:float(np.mean([v['first_mae']+v['chunk_mae']+v['gripper_mae'] for v in r['shifts'].values()]))
    scope=dict(source=str(a.checkpoint),train_windows=len(pairs),training_shifts_64px=list(range(-4,5)),
               diagnostic_shifts_64px=[-6,-4,-2,2,4,6],new_current_scene_used_for_training=False,
               trainable={g['name']:sum(p.numel() for p in g['params']) for g in groups},
               frozen='Action head, dynamics, routing, temporal/fusion, wrist adapter and all other components.',
               supervision='Original demonstrated commands; global-only image-content translations, identical shift throughout a history. Wrist and proprioception unchanged. No image reflection.',
               shared_encoder_note='CNN is shared, so clean wrist-feature preservation is explicitly trained and wrist perturbations require a separate final audit.',
               metric_scope='Existing demonstration fitting plus synthetic framing tests; not physical camera-motion success or independent task validation.',
               baseline=baseline,steps=a.steps,lr=a.lr,initialize=str(a.initialize),
               optimizer_restarted=bool(a.initialize),execution_authorized=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2))
    best_score=score(baseline)
    best_step=None
    started=time.monotonic()
    for step in range(1,a.steps+1):
        model.train()
        model.base.backbone.temporal.train()  # cuDNN GRU needs training mode for input gradients.
        model.base.backbone.temporal.flatten_parameters()
        # Equal demonstration sampling; keep real temporal histories intact.
        ids=torch.tensor([rng.choice(buckets[int(rng.integers(4))]) for _ in range(16)],device='cuda')
        dx=int(rng.choice([-4,-3,-2,-1,1,2,3,4]))
        clean,out,visual=forward_rgb(model,rgb[ids],state[ids],task[ids],dt[ids])
        shifted,_,shift_visual=forward_rgb(model,shift_global(rgb[ids],dx),state[ids],task[ids],dt[ids])
        loss=(precision_loss(clean,target[ids])+10*preserve_legal_predictions(clean,reference[ids])
              +precision_loss(shifted,target[ids])+2*preserve_legal_predictions(shifted,reference[ids])
              +10*boundary_penalty(clean)+5*boundary_penalty(shifted)
              +.2*F.mse_loss(visual,teacher_visual[ids])
              +.2*F.mse_loss(shift_visual[:,:,0],teacher_visual[ids,:,0])
              +F.mse_loss(visual[:,:,1],teacher_visual[ids,:,1]))
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,2.)
        optimizer.step()
        if step==1:
            gradient={g['name']:sum(float(p.grad.abs().sum()) for p in g['params'] if p.grad is not None) for g in groups}
            if any(x==0 for x in gradient.values()):
                raise ValueError('Expected active gradients')
            print('GRADIENTS',json.dumps(gradient),flush=True)
        if step%200 and step!=a.steps:
            continue
        result=evaluate()
        c,b=result['clean'],baseline['clean']
        checks={k:c[k]<=b[k]*1.05+1e-5 for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')}
        checks['no_clean_domain_regression']=c['violating_chunks']<=b['violating_chunks']
        for name in b['episodes']:
            for key in ('first_mae','gripper_mae'):
                checks[name+'/'+key]=c['episodes'][name][key]<=b['episodes'][name][key]*1.05+1e-5
        checks['shift_improvement']=score(result)<.9*score(baseline)
        row=dict(step=step,loss=float(loss),elapsed_seconds=time.monotonic()-started,metrics=result,
                 checks=checks,score=score(result),eligible=all(checks.values()))
        with (a.output/'progress.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print('STEP',step,'clean',[round(c[k],5) for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')],
              'violations',c['violating_chunks'],'shift_score',row['score'],'eligible',row['eligible'],flush=True)
        if row['eligible'] and row['score']<best_score:
            best_score=row['score'];best_step=step
            atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                         'variant':'global_view_translation_tolerance','step':step,'visual_tolerance_source':str(a.checkpoint),
                         'metrics':result,'execution_authorized':False},a.output/'best_NOT_DEPLOYABLE.pt')
            (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
    atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                 'variant':'global_view_translation_tolerance_unselected','step':a.steps,
                 'visual_tolerance_source':str(a.checkpoint),'execution_authorized':False},a.output/'last_NOT_DEPLOYABLE.pt')
    (a.output/'result.json').write_text(json.dumps(dict(best_step=best_step,best_score=best_score,
           baseline_score=score(baseline),steps_completed=a.steps,execution_authorized=False,robot_commands_sent=False),indent=2))


if __name__=='__main__':
    main()
