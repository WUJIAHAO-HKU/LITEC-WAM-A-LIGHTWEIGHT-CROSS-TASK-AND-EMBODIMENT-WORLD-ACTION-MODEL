"""Check temporal alignment and unchanged real labels before appearance fitting."""
from pathlib import Path
import argparse
import torch
from train_tape_spatial import SpatialData
from train_multitask import load_policy
from spatial_tape_wam import SpatialTapeWAM


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--intervals',type=Path)
    p.add_argument('--appearance',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parent
    data=SpatialData(root/'tape_in_three_episodes_20260919_v1/real_cache.pt',
        root/'tape_spatial_maps_20260919.pt',args.appearance or root/'tape_appearance_maps_20260919_v1.pt',args.intervals)
    if args.intervals:
        assert [len(data.fit_pairs(i)) for i in range(3)]==[457,423,283]
        for i,ep in enumerate(data.episodes):
            lo,hi=data.fit_bounds(i)
            batch=data.batch([(i,lo),(i,hi-1)])
            assert torch.equal(batch[3][0],ep['action'][lo:lo+data.h])
            assert torch.equal(batch[0][0],ep['visual'][lo-data.c+1:lo+1])
            assert torch.equal(batch[4][1],ep['visual'][hi:hi+data.h])
        print('PASS: interval selection preserves original actions, causal history and future alignment',flush=True)
    assert not set(data.appearance['train_variants']) & set(data.appearance['dev_variants'])
    pairs=[(0,4),(1,32),(2,100)];variants=[data.appearance['train_variants'][-1],data.appearance['dev_variants'][-1],-1]
    clean=data.batch(pairs);aug=data.appearance_batch(pairs,variants)
    for idx in (1,2,3,5): assert torch.equal(clean[idx],aug[idx]), 'Real state/action labels changed'
    for j,((i,t),v) in enumerate(zip(pairs,variants)):
        if v<0:
            for idx in (0,4,6): assert torch.equal(clean[idx][j],aug[idx][j])
        else:
            ep=data.appearance['episodes'][i]
            assert torch.equal(aug[0][j],ep['visual'][v,t-data.c+1:t+1])
            assert torch.equal(aug[4][j],ep['visual'][v,t+1:t+data.h+1])
            assert torch.equal(aug[6][j],ep['spatial'][v,t-data.c+1:t+1].float())
    parent,payload=load_policy(root/'tape_precision_20260919_v1/best.pt')
    model=SpatialTapeWAM(parent.backbone,payload['rank'],payload['tasks']).cuda()
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith('spatial_observation_adapter.') for k in missing.missing_keys)
    model.train()  # cuDNN GRU backward requires train mode, even with frozen weights.
    losses=model.objective(*aug)
    assert torch.isfinite(losses['total'])
    losses['total'].backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in model.spatial_observation_adapter.parameters())
    print('PASS: real labels unchanged; appearance history/future aligned; clean branch exact; frozen core no gradients; adapters receive gradients',flush=True)


if __name__=='__main__': main()
