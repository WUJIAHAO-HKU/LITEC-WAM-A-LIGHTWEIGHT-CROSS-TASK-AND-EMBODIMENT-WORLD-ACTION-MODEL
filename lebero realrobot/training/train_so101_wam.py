"""Fit one real successful demo, preserving the paper WAM's shared core.

No serial imports or robot commands. Holdout is within ONE trajectory, not an
independent-task success estimate. The final full-fit stage uses all windows.
"""
from __future__ import annotations
import argparse
import json
import os
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import SO101WAM, build_backbone, normalize, denormalize, JOINTS, SIDES


def atomic_save(payload,path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload,temporary)
    os.replace(temporary,path)


def prepare_data(path,backbone,device,out):
    rows=[json.loads(line) for line in (path/'trajectory.jsonl').read_text().splitlines() if line.strip()]
    metadata=json.loads((path/'metadata.json').read_text())
    if not metadata['complete'] or len(rows)!=metadata['sample_count']:
        raise ValueError('Incomplete recording')
    if metadata['camera_mapping'] != {'front':2,'left_wrist':3,'right_wrist':1}:
        raise ValueError('Camera provenance differs from inspected successful recording')
    q=torch.tensor([[row['follower_actual'][s][j] for s in SIDES for j in JOINTS] for row in rows])
    a=torch.tensor([[row['follower_goal'][s][j] for s in SIDES for j in JOINTS] for row in rows])
    if not torch.isfinite(q).all() or not torch.isfinite(a).all(): raise ValueError('Invalid positions')
    if (normalize(q).abs()>1.001).any() or (normalize(a).abs()>1.001).any(): raise ValueError('Position outside recording units')
    times=np.array([r['t'] for r in rows]); dt=np.diff(times)
    if np.any(dt<=0): raise ValueError('Non-increasing timestamps')
    views=[]; ages={}; duplicate_counts={}
    for role in ('front','right_wrist'):
        images=[]; sequences=[]; camera_age=[]
        for row in rows:
            file=path/row['images'][role]
            bgr=cv2.imread(str(file))
            if bgr is None: raise ValueError(f'Unreadable image: {file}')
            images.append(cv2.cvtColor(cv2.resize(bgr,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
            sequences.append(row['camera'][role]['sequence'])
            camera_age.append(row['sampled_monotonic']-row['camera'][role]['captured_monotonic'])
        duplicate_counts[role]=len(sequences)-len(set(sequences))
        ages[role]={'min':min(camera_age),'max':max(camera_age),'p95':float(np.quantile(camera_age,.95))}
        with torch.no_grad():
            parts=[]
            for start in range(0,len(images),128):
                x=torch.from_numpy(np.stack(images[start:start+128])).permute(0,3,1,2).to(device).float()/127.5-1
                parts.append(backbone.visual(x).cpu())
            views.append(torch.cat(parts))
    features=torch.stack(views,1).to(device)
    states,actions=normalize(q).to(device),normalize(a).to(device)
    c,h=backbone.context_frames,backbone.horizon
    indices=np.arange(c-1,len(rows)-h)
    # Disjoint, contiguous held-out intervals across different phases. Training
    # contexts, action targets and future targets cannot overlap these frames.
    blocks=[(int(len(rows)*f),int(len(rows)*f)+18) for f in (.15,.35,.55,.75,.90)]
    held_frames=np.zeros(len(rows),dtype=bool)
    for lo,hi in blocks: held_frames[lo:hi]=True
    train=[i for i in indices if not held_frames[i-c+1:i+h+1].any()]
    val=[i for i in indices if held_frames[i-c+1:i+h+1].all()]
    if len(val)<20: raise ValueError('Insufficient purged held-out windows')
    report={'recording':str(path),'frames':len(rows),'duration_seconds':float(times[-1]-times[0]),
            'dt_median_s':float(np.median(dt)),'dt_p95_s':float(np.quantile(dt,.95)),
            'effective_hz':float((len(rows)-1)/(times[-1]-times[0])),
            'physical_camera_mapping':{'front':'images/front','left_wrist':'images/right_wrist'},
            'camera_age_s':ages,'duplicate_camera_sequences':duplicate_counts,
            'train_windows':len(train),'heldout_windows':len(val),'fullfit_windows':len(indices),
            'heldout_frame_blocks':blocks,'context_frames':c,'horizon':h,
            'action_label':'same-frame follower_goal (actual state sampled before issuing this command)',
            'future_visual_label':'frozen paper encoder of observed front RGB at t+1..t+H',
            'split_note':'Purged blocks within one demo; NOT independent episode/task generalization',
            'final_stage_note':'Full-fit uses all windows; its errors are training reconstruction errors'}
    (out/'data_audit.json').write_text(json.dumps(report,indent=2))
    print('DATA_AUDIT '+json.dumps(report),flush=True)
    return features,states,actions,train,val,indices.tolist(),report


def batch(data,ids,c,h):
    features,states,actions=data
    ids=torch.as_tensor(ids,device=states.device,dtype=torch.long)
    context_ids=ids[:,None]+torch.arange(1-c,1,device=ids.device)
    action_ids=ids[:,None]+torch.arange(h,device=ids.device)
    future_ids=action_ids+1
    return features[context_ids],states[context_ids],actions[action_ids],features[future_ids,0]


@torch.no_grad()
def evaluate(model,data,ids,batch_size=64):
    model.eval()
    errors=[]; anchors=[]; baseline=[]; losses={}; count=0; world_variance=[]
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(1234)
        for start in range(0,len(ids),batch_size):
            v,s,a,f=batch(data,ids[start:start+batch_size],model.backbone.context_frames,model.horizon)
            pred=model(v,s)
            values=model.losses(pred,a,f)
            for k,x in values.items(): losses[k]=losses.get(k,0)+x.item()*len(v)
            errors.append((denormalize(model.flow_prediction(pred))-denormalize(a)).abs().cpu())
            anchors.append((denormalize(pred['anchor'])-denormalize(a)).abs().cpu())
            baseline.append((denormalize(pred['current'])-denormalize(a)).abs().cpu())
            world_variance.append(f.cpu()); count+=len(v)
    error=torch.cat(errors); anchor=torch.cat(anchors); persistence=torch.cat(baseline)
    moving=persistence>1.0
    metrics={f'loss_{k}':v/count for k,v in losses.items()}
    metrics.update({'samples':count,'flow_native_mae':error.mean().item(),'flow_first_step_mae':error[:,0].mean().item(),
                    'flow_native_p95':torch.quantile(error.flatten(),.95).item(),
                    'flow_gripper_mae':error[...,[5,11]].mean().item(),
                    'flow_per_joint_mae':error.mean((0,1)).tolist(),
                    'anchor_native_mae':anchor.mean().item(),'persistence_native_mae':persistence.mean().item(),
                    'motion_element_flow_mae':error[moving].mean().item() if moving.any() else None,
                    'target_latent_variance':torch.cat(world_variance).var(dim=(0,1)).mean().item(),
                    'units':'LeRobot joint normalization units, NOT degrees; arm [-100,100], gripper [0,100]'})
    model.train()
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--screen-steps',type=int,default=800)
    p.add_argument('--fit-steps',type=int,default=2400); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--rank',type=int,default=32)
    p.add_argument('--seed',type=int,default=20260919); p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--resume',type=Path)
    p.add_argument('--endpoint-scale',type=float,default=1.)
    p.add_argument('--world-scale',type=float,default=1.)
    p.add_argument('--endpoint-every',type=int,default=4)
    p.add_argument('--fp32',action='store_true')
    args=p.parse_args()
    if args.fit_steps<1 or args.screen_steps<0 or args.endpoint_every<1 or args.endpoint_scale<=0:
        p.error('Invalid training schedule')
    if args.resume and args.screen_steps:
        p.error('Resuming a full-fit model cannot provide an uncontaminated holdout; use --screen-steps 0')
    args.output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(.78)
    payload=torch.load(args.base,map_location='cpu',weights_only=False)
    core=build_backbone(payload).to(device).eval()
    model=SO101WAM(core,args.rank).to(device)
    if args.resume:
        resumed=torch.load(args.resume,map_location=device,weights_only=False)
        if resumed['model_config']!=payload['model_config'] or resumed['rank']!=args.rank:
            raise ValueError('Resume architecture differs')
        model.load_state_dict(resumed['model'],strict=True)
        if not all(torch.equal(value.cpu(),payload['model'][key].cpu()) for key,value in core.state_dict().items()):
            raise ValueError('Resume shared backbone differs from supplied base')
        print('RESUMED '+str(args.resume),flush=True)
    print('PARAMETERS '+json.dumps(model.counts()),flush=True)
    features,states,actions,train,val,full,audit=prepare_data(args.data,core,device,args.output)
    data=(features,states,actions)
    atomic_save({'visual':features.cpu(),'state':states.cpu(),'actions':actions.cpu(),'audit':audit},args.output/'feature_cache.pt')
    (args.output/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2))
    history=open(args.output/'metrics.jsonl','w',buffering=1)
    best_screen=float('inf'); best_fit=float('inf'); start_time=time.monotonic()
    def save(name,stage,step,metrics):
        for parameter in core.parameters():
            if parameter.requires_grad or parameter.grad is not None: raise RuntimeError('Shared core got gradients')
        atomic_save({'schema':'litec-wam.so101-bimanual.v1','model':model.state_dict(),
          'model_config':payload['model_config'],'rank':args.rank,'stage':stage,'step':step,
          'base_checkpoint':str(args.base),'metrics':metrics,'data_audit':audit,'parameter_counts':model.counts(),
          'inference':{'flow_steps':8,'noise':'zeros','views':['front','left_wrist'],'action_dim':12,
                       'instruction':'Grasp the bottle with the left arm, grasp its cap with the right arm, put the cap onto the bottle, and place the bottle down.'}},args.output/name)
    initial=evaluate(model,data,full)
    print('INITIAL '+json.dumps(initial),flush=True)
    for stage,steps,available in [('purged_holdout',args.screen_steps,train),('fullfit',args.fit_steps,full)]:
        if stage=='fullfit' and (args.output/'best_holdout.pt').exists():
            model.load_state_dict(torch.load(args.output/'best_holdout.pt',map_location=device,weights_only=False)['model'])
        opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=args.lr,weight_decay=1e-5)
        model.train()
        for step in range(1,steps+1):
            lr=args.lr*(.1+.9*.5*(1+np.cos(np.pi*(step-1)/max(steps-1,1))))
            for group in opt.param_groups: group['lr']=lr
            ids=np.random.choice(available,args.batch_size,replace=True)
            v,s,a,f=batch(data,ids,core.context_frames,core.horizon)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not args.fp32):
                prediction=model(v,s)
                values=model.losses(prediction,a,f,endpoint=(step%args.endpoint_every==0),
                                    endpoint_scale=args.endpoint_scale,world_scale=args.world_scale)
            if not torch.isfinite(values['total']): raise RuntimeError('Nonfinite loss')
            values['total'].backward(); torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],5.)
            opt.step()
            if step==1 or step%50==0:
                print('TRAIN '+json.dumps({'stage':stage,'step':step,'seconds':round(time.monotonic()-start_time,1),
                      'lr':lr,**{k:float(v.detach()) for k,v in values.items()}}),flush=True)
            if step==steps or step%args.eval_every==0:
                evaluated=val if stage=='purged_holdout' else full
                metrics=evaluate(model,data,evaluated)
                record={'stage':stage,'step':step,'elapsed_s':time.monotonic()-start_time,'metrics':metrics}
                history.write(json.dumps(record)+'\n'); print('EVAL '+json.dumps(record),flush=True)
                score=metrics['flow_native_mae']+metrics['flow_gripper_mae']*.5
                if stage=='purged_holdout' and score<best_screen:
                    best_screen=score; save('best_holdout.pt',stage,step,metrics)
                if stage=='fullfit' and score<best_fit:
                    best_fit=score; save('best_fullfit.pt',stage,step,metrics)
                save('latest.pt',stage,step,metrics)
    best=torch.load(args.output/'best_fullfit.pt',map_location='cpu',weights_only=False)
    # Exact full-tensor comparison, not just a hash or requires_grad flag.
    unchanged=all(torch.equal(value.cpu(),best['model']['backbone.'+key]) for key,value in core.state_dict().items())
    original_unchanged=all(torch.equal(value.cpu(),payload['model'][key].cpu()) for key,value in core.state_dict().items())
    if not (unchanged and original_unchanged): raise RuntimeError('Shared core changed')
    result={'schema':best['schema'],'best_checkpoint':str(args.output/'best_fullfit.pt'),
            'best_fullfit_step':best['step'],'initial':initial,'fullfit_metrics':best['metrics'],
            'shared_core_exactly_unchanged':True,'parameter_counts':model.counts(),
            'peak_gpu_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
            'seconds':time.monotonic()-start_time,'physical_task_success':'NOT EVALUATED',
            'warning':'One successful demonstration, fullfit metrics are training-set errors, not task success or generalization.'}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)); history.close()
    print('COMPLETE '+json.dumps(result),flush=True)


if __name__=='__main__': main()
