"""Real-demonstration training; checkpoint selection uses development blocks only."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from so101_wam import build_backbone,denormalize
from multitask_wam import MultiTaskWAM
from multitask_data import RealDataset
from train_so101_wam import atomic_save


def load_policy(path,device='cuda'):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    core=build_backbone({'model_config':saved['model_config'],
                        'model':{k[9:]:v for k,v in saved['model'].items() if k.startswith('backbone.')}})
    variant=saved.get('model_variant','multitask_v1')
    if variant=='spatial_tape_v1':
        from spatial_tape_wam import SpatialTapeWAM
        model=SpatialTapeWAM(core,saved['rank'],saved['tasks'],saved['spatial_rank']).to(device)
    elif variant=='multitask_v1':
        model=MultiTaskWAM(core,saved['rank'],saved['tasks']).to(device)
    elif variant=='temporal_feedback_v1':
        from temporal_feedback_wam import TemporalFeedbackWAM
        model=TemporalFeedbackWAM(core,saved['rank'],saved['tasks']).to(device)
    else:
        raise ValueError(f'Unsupported model variant: {variant}')
    model.load_state_dict(saved['model'],strict=True)
    return model,saved


@torch.no_grad()
def evaluate(model,data,split='dev'):
    model.eval()
    results={}
    for task,ep in enumerate(data.episodes):
        collected={key:[] for key in ('action','gripper','first','still_action','world','still_world','state','command_state','endpoint')}
        pairs=data.pairs(split,task)
        for start in range(0,len(pairs),32):
            v,s,t,a,f,q=data.batch(pairs[start:start+32])
            out=model(v,s,t)
            pred=model.flow_prediction(out)
            forecast=model.world(v,s,t,a,out['context'])
            error=(denormalize(pred)-denormalize(a)).abs()
            collected['action'].append(error.flatten().cpu())
            collected['gripper'].append(error[...,[5,11]].flatten().cpu())
            collected['first'].append(error[:,0].flatten().cpu())
            collected['still_action'].append((denormalize(s[:,-1,None])-denormalize(a)).abs().flatten().cpu())
            collected['world'].append((forecast['future']-f).square().mean((1,3)).cpu())  # B,views
            collected['still_world'].append((v[:,-1,None]-f).square().mean((1,3)).cpu())
            collected['state'].append((denormalize(forecast['next_state'])-denormalize(q)).abs().flatten().cpu())
            collected['command_state'].append((denormalize(a)-denormalize(q)).abs().flatten().cpu())
            collected['endpoint'].append((pred-a).square().flatten().cpu())
        stats={key:torch.cat(value).mean().item() for key,value in collected.items()}
        stats['world_per_view']=torch.cat(collected['world']).mean(0).tolist()
        stats['still_world_per_view']=torch.cat(collected['still_world']).mean(0).tolist()
        stats['windows']=len(pairs)
        results[ep['task']]=stats
    keys=('action','gripper','first','still_action','world','still_world','state','command_state','endpoint')
    results['macro']={key:float(np.mean([results[ep['task']][key] for ep in data.episodes])) for key in keys}
    results['split']=split
    results['scope']='Within-demonstration purged blocks; not independent episodes and not task success.'
    model.train()
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','base','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--eval-every',type=int,default=1000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(.50)
    rng=np.random.default_rng(args.seed)
    data=RealDataset(args.cache)
    original=torch.load(args.base,map_location='cpu',weights_only=False)
    if args.resume:
        model,parent=load_policy(args.resume)
    else:
        model=MultiTaskWAM(build_backbone(original),tasks=len(data.episodes)).cuda()
    if not all(torch.equal(value.cpu(),original['model'][key]) for key,value in model.backbone.state_dict().items()):
        raise RuntimeError('Shared core changed or pretraining checkpoint mismatch')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update({'counts':model.counts(),
                   'test_used_for_selection':False,'language_conditioning':'three discrete task IDs, not free-form language'})
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    print('CONFIG '+json.dumps(config),flush=True)
    optimizer=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=args.lr,weight_decay=1e-5)
    best=float('inf'); start=time.monotonic(); model.train()
    history=open(args.output/'metrics.jsonl','w',buffering=1)
    def save(step,metrics):
        atomic_save({'schema':'litec-wam.multitask-so101.v1','model':model.state_dict(),
                     'model_config':original['model_config'],'rank':model.rank,'tasks':model.tasks,
                     'step':step,'seed':args.seed,'config':config,'dev_metrics':metrics,
                     'task_manifest':data.payload['manifest'],'physical_task_success':'NOT EVALUATED'},args.output/'best.pt')
    for step in range(1,args.steps+1):
        batch=data.sample(args.batch,rng)
        lr=args.lr*(.1+.9*.5*(1+math.cos(math.pi*(step-1)/max(1,args.steps-1))))
        for group in optimizer.param_groups: group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        losses=model.objective(*batch,endpoint=step%2==0)
        if not torch.isfinite(losses['total']): raise RuntimeError('Nonfinite training loss')
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],5.)
        optimizer.step()
        if step%200==0 or step==1:
            print('TRAIN '+json.dumps({'step':step,'seconds':time.monotonic()-start,**{k:float(v.detach()) for k,v in losses.items()}}),flush=True)
        if step%args.eval_every==0 or step==args.steps:
            metrics=evaluate(model,data,'dev')
            m=metrics['macro']; score=m['action']+.5*m['gripper']+.25*m['state']+100*m['world']
            row={'step':step,'seconds':time.monotonic()-start,'metrics':metrics,'selection_score':score}
            history.write(json.dumps(row)+'\n'); print('DEV '+json.dumps(row),flush=True)
            if score<best:
                best=score; save(step,metrics)
    unchanged=all(torch.equal(value.cpu(),original['model'][key]) for key,value in model.backbone.state_dict().items())
    if not unchanged: raise RuntimeError('Frozen core was modified')
    history.close()
    (args.output/'completed.json').write_text(json.dumps({'seconds':time.monotonic()-start,
        'best_dev_score':best,'shared_core_exactly_unchanged':True,'checkpoint':str(args.output/'best.pt'),
        'test_evaluated':False,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9},indent=2))
    print('COMPLETE '+str(args.output),flush=True)


if __name__=='__main__': main()
