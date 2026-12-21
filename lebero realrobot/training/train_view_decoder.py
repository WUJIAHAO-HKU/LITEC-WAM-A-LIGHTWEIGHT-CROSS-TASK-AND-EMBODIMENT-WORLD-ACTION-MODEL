"""Train an auxiliary renderer on real TRAIN frames only, selecting on development frames."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from multitask_wam import ViewDecoder
from train_so101_wam import atomic_save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(17); torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cudnn.allow_tf32=True
    data=torch.load(a.cache,map_location='cpu',weights_only=False)
    eps=data['episodes']; decoder=ViewDecoder(eps[0]['visual'].shape[-1]).cuda()
    parameters=sum(x.numel() for x in decoder.parameters())
    rng=np.random.default_rng(17)
    train=[(i,t,v) for i,ep in enumerate(eps) for t in torch.where(ep['frame_split']==0)[0].tolist() for v in range(2)]
    dev=[(i,t,v) for i,ep in enumerate(eps) for t in torch.where(ep['frame_split']==1)[0].tolist() for v in range(2)]
    def batch(items):
        z=torch.stack([eps[i]['visual'][t,v] for i,t,v in items]).cuda()
        views=torch.tensor([v for i,t,v in items],device='cuda')
        y=torch.stack([eps[i]['pixels'][t,v] for i,t,v in items]).cuda().float()/127.5-1
        return z,views,y
    opt=torch.optim.AdamW(decoder.parameters(),lr=3e-4,weight_decay=1e-5)
    best=float('inf')
    for step in range(1,a.steps+1):
        items=[train[int(k)] for k in rng.integers(len(train),size=32)]
        z,v,y=batch(items); decoder.train()
        pred=decoder(z,v)
        pixel=F.l1_loss(pred,y)
        edge=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])+F.l1_loss(pred[:,:,1:]-pred[:,:,:-1],y[:,:,1:]-y[:,:,:-1])
        loss=pixel+.25*edge
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step%200==0 or step==a.steps:
            decoder.eval(); errors=[]
            with torch.no_grad():
                for start in range(0,len(dev),32):
                    z,v,y=batch(dev[start:start+32])
                    errors.append((decoder(z,v)-y).abs().mean((1,2,3)).cpu())
            error=torch.cat(errors).mean().item()
            print(json.dumps({'step':step,'train_l1':pixel.item(),'dev_l1':error,'auxiliary_parameters':parameters}),flush=True)
            if error<best:
                best=error
                atomic_save({'schema':'litec-wam.auxiliary-renderer.v1','model':decoder.state_dict(),
                             'hidden':eps[0]['visual'].shape[-1],'dev_l1':error,'step':step,
                             'parameters':parameters,'resolution':128,'trained_on':'train frames only',
                             'not_part_of_deployed_policy':True},a.output/'best.pt')
    (a.output/'completed.json').write_text(json.dumps({'best_dev_l1':best,'parameters':parameters,
                                                     'test_frames_used':False},indent=2))


if __name__=='__main__': main()
