"""Compose independent cameras from TRAIN-only real-demo feature variants."""
import torch


def camera_pools(appearance):
    neutral=dict(gain=1.,gamma=1.,contrast=1.,dx=0,dy=0,warmth=0.,gradient=0.)
    train=set(appearance['train_variants']);dev=set(appearance['dev_variants'])
    if not train or train&dev:raise ValueError('Invalid train/selection split')
    pools=[]
    for role in ('global_view','wrist_view'):
        ids=[i for i in sorted(train) if appearance['transforms'][i]['split']=='train'
             and appearance['transforms'][i][role]!=neutral]
        if not ids:raise ValueError('No nontrivial training variants for '+role)
        pools.append(ids)
    return pools


def joint_camera_batch(data,pairs,global_variants,wrist_variants):
    if len(pairs)!=len(global_variants) or len(pairs)!=len(wrist_variants):
        raise ValueError('Per-example camera variants must match the batch')
    allowed=set(data.appearance['train_variants'])-set(data.appearance['dev_variants'])
    if any(int(k) not in allowed for k in [*global_variants,*wrist_variants]):
        raise ValueError('Selection variants must never enter training')
    v,s,task,a,f,q,sp=data.batch(pairs)
    for j,(i,t) in enumerate(pairs):
        ep=data.appearance['episodes'][i]
        for camera,indices in enumerate((global_variants,wrist_variants)):
            k=int(indices[j])
            v[j,:,camera]=ep['visual'][k,t-data.c+1:t+1,camera]
            f[j,:,camera]=ep['visual'][k,t+1:t+data.h+1,camera]
            sp[j,:,camera]=ep['spatial'][k,t-data.c+1:t+1,camera].float()
    return v,s,task,a,f,q,sp


class HardJointReplay:
    """Bounded, training-only replay; no generated actions or selection images."""
    def __init__(self,capacity=256):
        self.capacity=capacity;self.records={}
    def update(self,pairs,global_ids,wrist_ids,scores):
        if not len(pairs)==len(global_ids)==len(wrist_ids)==len(scores):raise ValueError('Hard replay size mismatch')
        for (i,t),g,w,score in zip(pairs,global_ids,wrist_ids,scores):
            score=float(score)
            if not torch.isfinite(torch.tensor(score)) or score<0:raise ValueError('Invalid replay priority')
            self.records[(int(i),int(t),int(g),int(w))]=score
        self.records=dict(sorted(self.records.items(),key=lambda x:-x[1])[:self.capacity])
    def sample(self,n,rng):
        keys=list(self.records)
        if not keys:return []
        return [keys[int(i)] for i in rng.choice(len(keys),min(n,len(keys)),replace=False)]
