"""Global spatial-adapter consistency, original action supervision retained.

Live static inputs have NO action labels. Reference outputs are preservation
targets only. Last capture is excluded from training and model selection.
"""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import encode_rgb
from repair_tape_boundaries import boundary_penalty,precision_loss,preserve_legal_predictions
from validate_command_future_feedback import metrics
from global_view_shift import shift_global
from train_so101_wam import atomic_save

def augment(rgb,kind):
    if kind=='clean':return rgb
    if kind in ('left','right'):return shift_global(rgb,-1 if kind=='left' else 1)
    if kind in ('far_left','far_right'):return shift_global(rgb,-2 if kind=='far_left' else 2)
    if kind in ('up','down','far_up','far_down'):
        dy=(-1 if kind.endswith('up') else 1)*(2 if kind.startswith('far_') else 1)
        source=rgb[:,:,0].float();b,t,c,h,w=source.shape
        pad=abs(dy);padded=torch.nn.functional.pad(source.reshape(-1,c,h,w),(0,0,pad,pad),mode='replicate')
        x=rgb.float().clone();x[:,:,0]=padded[...,pad-dy:pad-dy+h,:].reshape_as(source)
        return x
    if kind not in ('dim','bright'):raise ValueError('Unknown image perturbation')
    x=rgb.float().clone();x[:,:,0]*=.9 if kind=='dim' else 1.1
    return x.clamp(0,255)

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2400);p.add_argument('--lr',type=float,default=2e-6)
    p.add_argument('--wide-global',action='store_true')
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(2311);rng=np.random.default_rng(2311)
    m,pack=load_candidate(a.checkpoint,'cuda');scenes=SavedScenes();pairs=scenes.pairs['recorded']
    blocks=[scenes.batch(pairs[i:i+32]) for i in range(0,len(pairs),32)]
    rgb,state,task,dt,target=[torch.cat([b[k] for b in blocks]) for k in range(5)]
    static=torch.load(a.inputs,map_location='cpu',weights_only=False)
    if static.get('has_action_labels') is not False or len(static['rgb'])!=3:raise ValueError('Expected three input-only captures')
    sr,ss,sd=[static[k].cuda() for k in ('rgb','state','timing')];st=torch.ones(3,device='cuda',dtype=torch.long)
    kinds=('clean','left','right','dim','bright')
    if a.wide_global:kinds+=('up','down','far_left','far_right','far_up','far_down')
    cache={}
    with torch.no_grad():
        for kind in kinds:
            enc=[encode_rgb(m,augment(rgb[i:i+32],kind)) for i in range(0,len(rgb),32)]
            cache[kind]=tuple(torch.cat([v[k] for v in enc]) for k in range(2))
            print('CACHED_DEMOS',kind,len(rgb),flush=True)
        static_cache={k:encode_rgb(m,augment(sr,k)) for k in kinds}
        # Each static sample retains its own wrist and timing, with reference
        # global history from capture 0. Do not teach a ground-truth action.
        ref_rgb=sr.clone();ref_rgb[:,:,0]=sr[0:1,:,0]
        rv,rsp=encode_rgb(m,ref_rgb)
        static_ref=m(rv,ss,st,rsp,sd)[0].detach()
        clean_ref=torch.cat([m(cache['clean'][0][i:i+64],state[i:i+64],task[i:i+64],cache['clean'][1][i:i+64],dt[i:i+64])[0]
                             for i in range(0,len(rgb),64)])
    m.requires_grad_(False);module=m.base.spatial_observation_adapter[0];module.requires_grad_(True)
    parameters=list(module.parameters());opt=torch.optim.AdamW(parameters,lr=a.lr,weight_decay=0)
    train_ids=torch.tensor([0,1],device='cuda');scale=state.new_tensor([100]*5+[50]+[100]*5+[50])
    subset=torch.tensor(np.linspace(0,len(rgb)-1,128,dtype=int),device='cuda')
    buckets={i:[k for k,(ep,_) in enumerate(pairs) if ep==i] for i in range(len(scenes.data.episodes))}
    def predict(kind,ids):
        v,sp=cache[kind];return m(v[ids],state[ids],task[ids],sp[ids],dt[ids])[0]
    @torch.no_grad()
    def evaluate(include_holdout=False):
        m.eval();pred=torch.cat([predict('clean',slice(i,i+64)) for i in range(0,len(rgb),64)])
        clean=metrics(pred,target)
        clean['episodes']={str(i):metrics(pred[ids],target[ids]) for i,ids in buckets.items()}
        shifted={k:metrics(predict(k,subset),target[subset]) for k in kinds[1:]}
        ids=torch.arange(3,device='cuda') if include_holdout else train_ids
        pp=torch.stack([m(v[ids],ss[ids],st[ids],sp[ids],sd[ids])[0] for v,sp in static_cache.values()])
        change=(pp-static_ref[ids][None]).abs()*scale
        static_result=dict(max_reference_first_change=float(change[:,:,0].max()),
            mean_reference_first_change=float(change[:,:,0].mean()),
            violating_chunks=int((pp.abs()>1+1e-7).any((-1,-2)).sum()),
            right_shoulder_delta=((pp[:,:,0,7]-ss[ids,-1,7][None])*100).tolist(),
            max_first_delta_native=float(((pp[:,:,0]-ss[ids,-1][None]).abs()*scale).max()))
        return dict(clean=clean,augmented_demos=shifted,static=static_result)
    baseline=evaluate();best=float('inf');best_step=None
    scope=dict(source=str(a.checkpoint),steps=a.steps,lr=a.lr,trainable_parameters=sum(p.numel() for p in parameters),
        trained_component='base.spatial_observation_adapter[0] only',frozen='CNN, wrist adapter, fusion, dynamics, router, flow head, timing adapter',
        original_demo_windows=len(rgb),static_training_sources=static['sources'][:2],
        global_image_perturbations=kinds,
        static_heldout_source=static['sources'][2],static_targets='Teacher output with reference global image; NOT action ground truth',
        baseline=baseline,execution_authorized=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2));start=time.monotonic()
    for step in range(1,a.steps+1):
        m.train();m.base.backbone.temporal.train();m.base.backbone.temporal.flatten_parameters()
        ids=torch.tensor([rng.choice(buckets[int(rng.integers(len(buckets)))]) for _ in range(16)],device='cuda')
        kind=kinds[int(rng.integers(1,len(kinds)))];clean=predict('clean',ids);aug=predict(kind,ids)
        v,sp=static_cache[kinds[int(rng.integers(len(kinds)))]]
        static_pred=m(v[train_ids],ss[train_ids],st[train_ids],sp[train_ids],sd[train_ids])[0]
        # Learn reference-consistent features rather than shrinking all actions.
        loss=(precision_loss(clean,target[ids])+15*preserve_legal_predictions(clean,clean_ref[ids])
            +.3*precision_loss(aug,target[ids])+preserve_legal_predictions(aug,clean_ref[ids])
            +3*preserve_legal_predictions(static_pred,static_ref[train_ids])
            +10*boundary_penalty(clean)+5*boundary_penalty(aug)+10*boundary_penalty(static_pred,.2))
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);opt.step()
        if step==1:
            grad=sum(float(p.grad.abs().sum()) for p in parameters if p.grad is not None)
            if grad==0:raise ValueError('No active gradient')
            print('GRADIENT_SUM',grad,flush=True)
        if step%200 and step!=a.steps:continue
        result=evaluate();c=result['clean'];b=baseline['clean']
        checks={k:c[k]<=b[k]*1.05+1e-5 for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail')}
        checks['no_demo_domain_regression']=c['violating_chunks']==0
        checks['static_domain']=result['static']['violating_chunks']==0
        checks['static_first_delta']=result['static']['max_first_delta_native']<6
        for ep in buckets:
            for key in ('first_mae','gripper_mae'):
                checks[f'episode{ep}/{key}']=c['episodes'][str(ep)][key]<=b['episodes'][str(ep)][key]*1.05+1e-5
        checks['augmented_precision']=all(result['augmented_demos'][k]['chunk_mae']<=baseline['augmented_demos'][k]['chunk_mae']*1.05 for k in kinds[1:])
        score=result['static']['max_reference_first_change'];eligible=all(checks.values())
        row=dict(step=step,loss=float(loss),elapsed_seconds=time.monotonic()-start,metrics=result,checks=checks,eligible=eligible,score=score)
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('STEP',step,'score',round(score,4),'clean_first',round(c['first_mae'],5),'bad',c['violating_chunks'],'eligible',eligible,flush=True)
        if eligible and score<best:
            best=score;best_step=step
            atomic_save({**pack,'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'step':step,
                'variant':'global_static_view_consistency','consistency_source':str(a.checkpoint),'execution_authorized':False},a.output/'best_NOT_DEPLOYABLE.pt')
            (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
    if best_step is not None:
        chosen=torch.load(a.output/'best_NOT_DEPLOYABLE.pt',map_location='cpu',weights_only=False)
        m.load_state_dict(chosen['model']);final=evaluate(include_holdout=True)
    else:final=None
    (a.output/'result.json').write_text(json.dumps(dict(best_step=best_step,best_score=best if best_step else None,
        steps_completed=a.steps,selected_model_final_audit=final,heldout_used_for_selection=False,
        scope='Input consistency and demo fitting, not action correctness or physical success',execution_authorized=False,robot_commands_sent=False),indent=2))
    print('FINISHED',best_step,best,flush=True)

if __name__=='__main__':main()
