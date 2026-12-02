"""Matched-budget clean/visual-augmented training, episode-disjoint development evaluation."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from multitask_data import RealDataset
from multitask_wam import MultiTaskWAM
from so101_wam import build_backbone,denormalize
from train_multitask import load_policy
from train_so101_wam import atomic_save
from train_tape_episodes import episode_pairs


class RobustData(RealDataset):
    def __init__(self,cache,augment,device='cuda'):
        super().__init__(cache,device)
        payload=torch.load(augment,map_location='cpu',weights_only=False)
        if [x['recording'] for x in payload['episodes']]!=[x['recording'] for x in self.episodes]:
            raise ValueError('Augmentation/source episode mismatch')
        self.augment=[{k:x[k].to(device) for k in ('train','validation')} for x in payload['episodes']]
        self.important=[]
        for i,ep in enumerate(self.episodes):
            indices=[]
            for _,t in episode_pairs(self,[i]):
                delta=(denormalize(ep['action'][t:t+self.h])-denormalize(ep['state'][t])).abs()
                if delta[:,[5,11]].max()>3 or delta[:,:5].max()>6 or delta[:,6:11].max()>6:
                    indices.append(t)
            self.important.append(indices)

    def augmented_batch(self,pairs,variants,split):
        v,s,t,a,f,q=super().batch(pairs)
        for j,((ep,frame),variant) in enumerate(zip(pairs,variants)):
            if variant<0:continue
            features=self.augment[ep][split][variant]
            v[j]=features[frame-self.c+1:frame+1].float()
            f[j]=features[frame+1:frame+self.h+1].float()
        return v,s,t,a,f,q

    def sample_training(self,ids,n,rng,augmented):
        pairs=[]
        for i in rng.choice(ids,n):
            if self.important[i] and rng.random()<.4:t=int(rng.choice(self.important[i]))
            else:t=int(rng.integers(self.c-1,len(self.episodes[i]['state'])-self.h))
            pairs.append((int(i),t))
        variants=[int(rng.integers(len(self.augment[i]['train']))) if augmented and rng.random()<.75 else -1 for i,_ in pairs]
        return self.augmented_batch(pairs,variants,'train')


@torch.no_grad()
def evaluate(model,data,ids,variants=(-1,),cap=None):
    was_training=model.training;model.eval()
    results={}
    for i in ids:
        pairs=episode_pairs(data,[i])
        if cap and len(pairs)>cap:pairs=[pairs[k] for k in np.linspace(0,len(pairs)-1,cap,dtype=int)]
        for variant in variants:
            all_errors=[];world=[];persistence=[];grip_errors=[];next_state_errors=[];command_errors=[]
            for j in range(0,len(pairs),32):
                batch_pairs=pairs[j:j+32]
                v,s,t,a,f,q=data.augmented_batch(batch_pairs,[variant]*len(batch_pairs),'validation')
                out=model(v,s,t);pred=model.flow_prediction(out)
                future=model.world(v,s,t,a,out['context'])
                err=(denormalize(pred)-denormalize(a)).abs()
                all_errors.append(err.cpu())
                world.append((future['future']-f).square().mean((1,3)).cpu())
                persistence.append((v[:,-1,None]-f).square().mean((1,3)).cpu())
                next_state_errors.append((denormalize(future['next_state'])-denormalize(q)).abs().flatten().cpu())
                command_errors.append((denormalize(a)-denormalize(q)).abs().flatten().cpu())
                changing=(denormalize(a)-denormalize(s[:,-1,None])).abs()[:,:,[5,11]].amax((1,2))>3
                if changing.any():grip_errors.append(err[changing][...,[5,11]].flatten().cpu())
            error=torch.cat(all_errors)
            results[f"{data.episodes[i]['recording']}/view{variant}"]={
                'action_mae':error.mean().item(),'first_mae':error[:,0].mean().item(),
                'gripper_mae':error[:,:,[5,11]].mean().item(),'first_p95':torch.quantile(error[:,0].flatten(),.95).item(),
                'changing_gripper_mae':torch.cat(grip_errors).mean().item() if grip_errors else None,
                'world_mse_per_view':torch.cat(world).mean(0).tolist(),
                'persistence_mse_per_view':torch.cat(persistence).mean(0).tolist(),
                'next_state_mae':torch.cat(next_state_errors).mean().item(),
                'command_state_baseline_mae':torch.cat(command_errors).mean().item(),
                'windows':len(pairs)}
    groups=list(results.values())
    macro={k:float(np.mean([x[k] for x in groups])) for k in ('action_mae','first_mae','gripper_mae','first_p95')}
    macro['worst_action_mae']=max(x['action_mae'] for x in groups)
    model.train(was_training)
    return {'groups':results,'macro':macro}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','augmentation','base','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--holdout')
    p.add_argument('--augmented',action='store_true')
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=2000)
    args=p.parse_args()
    if args.holdout and args.resume:p.error('No real-adapted initialization for episode-held-out runs')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(.35)
    data=RobustData(args.cache,args.augmentation)
    held=[i for i,e in enumerate(data.episodes) if e['recording']==args.holdout]
    if args.holdout and len(held)!=1:raise ValueError('Holdout not found')
    train=[i for i in range(len(data.episodes)) if i not in held]
    original=torch.load(args.base,map_location='cpu',weights_only=False)
    model=load_policy(args.resume)[0] if args.resume else MultiTaskWAM(build_backbone(original),tasks=3).cuda()
    def unchanged():return all(torch.equal(v.cpu(),original['model'][k]) for k,v in model.backbone.state_dict().items())
    if not unchanged():raise ValueError('Shared core differs')
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg.update(train_recordings=[data.episodes[i]['recording'] for i in train],
        heldout_recordings=[data.episodes[i]['recording'] for i in held],
        counts=model.counts(),augmented_fraction=.75 if args.augmented else 0,
        important_sampling_fraction=.4,synthetic_action_fraction=0,
        selection_scope='Camera-transform validation on training episodes; full holdout episode queried only after checkpoint selection',
        evaluation_scope='Three-demo development cross-validation, NOT a fresh test set or real-world success')
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print('CONFIG '+json.dumps(cfg),flush=True)
    rng=np.random.default_rng(args.seed)
    params=[v for v in model.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-5)
    best=float('inf');start=time.monotonic()
    def save(step,metrics,score):
        atomic_save({'schema':'litec-wam.multitask-so101.v1','model':model.state_dict(),
            'model_config':original['model_config'],'rank':model.rank,'tasks':model.tasks,
            'step':step,'seed':args.seed,'config':cfg,'task_manifest':data.payload['manifest'],
            'selection_metrics':metrics,'selection_score':score,'physical_task_success':'NOT EVALUATED'},args.output/'best.pt')
    # Include the parent checkpoint: fine-tuning may regress under visual perturbations.
    for step in range(args.steps+1):
        if step:
            model.train()
            batch=data.sample_training(train,args.batch,rng,args.augmented)
            for group in optimizer.param_groups:
                group['lr']=args.lr*(.05+.95*.5*(1+math.cos(math.pi*(step-1)/max(1,args.steps-1))))
            optimizer.zero_grad(set_to_none=True)
            losses=model.objective(*batch,endpoint=True)
            if not torch.isfinite(losses['total']):raise RuntimeError('Nonfinite loss')
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step()
            if step%500==0 or step==1:
                print('TRAIN '+json.dumps({'step':step,'seconds':time.monotonic()-start,
                    **{k:float(v.detach()) for k,v in losses.items()}}),flush=True)
        if step%args.eval_every==0 or step==args.steps:
            metrics=evaluate(model,data,train,variants=(-1,0,1,2,3,4,5),cap=96)
            m=metrics['macro'];score=m['action_mae']+.5*m['gripper_mae']+.25*m['worst_action_mae']+.1*m['first_p95']
            row={'step':step,'seconds':time.monotonic()-start,'score':score,'metrics':metrics}
            with (args.output/'metrics.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
            print('VALIDATE '+json.dumps({'step':step,'score':score,**m}),flush=True)
            if score<best:best=score;save(step,metrics,score)
    if not unchanged():raise RuntimeError('Frozen shared core changed')
    saved=torch.load(args.output/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(saved['model'])
    result={'train_raw':evaluate(model,data,train,(-1,)),
            'heldout_raw':evaluate(model,data,held,(-1,)) if held else None,
            'heldout_visual_changes':evaluate(model,data,held,(0,1,2,3,4,5)) if held else None,
            'selected_step':saved['step'],'best_score':best,'seconds':time.monotonic()-start,
            'core_unchanged':True,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
            'real_world_success':'NOT EVALUATED','synthetic_action_labels_used':False}
    (args.output/'completed.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE '+str(args.output),flush=True)


if __name__=='__main__':main()
