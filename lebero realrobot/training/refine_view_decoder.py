"""Decoder-only refinement. Frozen policy/encoder; no future pixels at inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from multitask_wam import ViewDecoder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','resume','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(83);rng=np.random.default_rng(83)
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    eps=torch.load(a.cache,map_location='cpu',weights_only=False)['episodes']
    parent=torch.load(a.resume,map_location='cpu',weights_only=False)
    model=ViewDecoder(parent['hidden']).cuda();model.load_state_dict(parent['model'])
    samples={name:[(i,t,v) for i,e in enumerate(eps) for t in torch.where(e['frame_split']==split)[0].tolist() for v in range(2)]
             for name,split in [('train',0),('dev',1),('test',2)]}
    def batch(items):
        z=torch.stack([eps[i]['visual'][t,v] for i,t,v in items]).cuda()
        view=torch.tensor([v for i,t,v in items],device='cuda')
        target=torch.stack([eps[i]['pixels'][t,v] for i,t,v in items]).cuda().float()/127.5-1
        return z,view,target
    @torch.no_grad()
    def evaluate(split):
        model.eval();errors=[]
        for start in range(0,len(samples[split]),64):
            z,v,y=batch(samples[split][start:start+64]);pred=model(z,v)
            errors.append((pred-y).abs().mean((1,2,3)).cpu()*127.5)
        return float(torch.cat(errors).mean())
    initial_dev=evaluate('dev');initial_test=evaluate('test')
    # Test baseline is descriptive only; selection below consults development error exclusively.
    best=initial_dev;best_step=0
    def save(step,error):
        torch.save({**{k:v for k,v in parent.items() if k!='model'},'model':model.state_dict(),
            'step':step,'source_checkpoint':str(a.resume),'dev_l1':error/127.5,
            'training_cache':str(a.cache),'trained_on':'frame_split==0 only; model selection frame_split==1',
            'policy_changed':False,'not_part_of_deployed_policy':True},a.output/'best.pt')
    save(0,best)
    print(json.dumps(dict(initial_dev_pixel_mae=initial_dev,initial_test_pixel_mae=initial_test,
                         samples={k:len(v) for k,v in samples.items()})),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    for step in range(1,a.steps+1):
        model.train();items=[samples['train'][i] for i in rng.integers(len(samples['train']),size=64)]
        z,v,y=batch(items);pred=model(z,v)
        l1=F.l1_loss(pred,y)
        edge=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])+F.l1_loss(pred[:,:,1:]-pred[:,:,:-1],y[:,:,1:]-y[:,:,:-1])
        loss=l1+.5*edge
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%200==0 or step==a.steps:
            error=evaluate('dev')
            row=dict(step=step,train_pixel_mae=float(l1)*127.5,dev_pixel_mae=error)
            print(json.dumps(row),flush=True)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if error<best:best=error;best_step=step;save(step,error)
    chosen=torch.load(a.output/'best.pt',map_location='cuda',weights_only=False);model.load_state_dict(chosen['model'])
    final_test=evaluate('test')
    report=dict(initial_dev_pixel_mae=initial_dev,final_dev_pixel_mae=best,initial_test_pixel_mae=initial_test,
        final_test_pixel_mae=final_test,best_step=best_step,training_steps=a.steps,
        decoder_parameters=sum(p.numel() for p in model.parameters()),policy_weights_changed=False,
        split_scope='Held-out frames within fitted demonstration episodes; NOT independent task trials.',
        test_used_for_selection=False,robot_commands_sent=False)
    (a.output/'completed.json').write_text(json.dumps(report,indent=2));print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':main()
