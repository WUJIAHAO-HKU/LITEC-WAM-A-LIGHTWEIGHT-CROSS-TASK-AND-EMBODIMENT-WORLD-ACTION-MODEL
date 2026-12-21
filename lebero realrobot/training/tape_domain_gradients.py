"""Cap augmentation gradient norm relative to real clean-demo gradients.

This balances optimization influence, NOT a guarantee about task success or
monotonic loss under AdamW. Both branches retain action AND world objectives.
"""
import torch


def balanced_gradients(clean,augmented,groups,weight=.5):
    if len(clean)!=len(augmented) or len(clean)!=len(groups) or not 0<weight<=1:
        raise ValueError('Mismatched gradient lists or invalid augmentation weight')
    reference=next((g for g in list(clean)+list(augmented) if g is not None),None)
    if reference is None:raise ValueError('No gradients')
    output=[None]*len(clean);stats={}
    for group in sorted(set(groups)):
        ids=[i for i,g in enumerate(groups) if g==group]
        def norm(values):
            terms=[values[i].square().sum() for i in ids if values[i] is not None]
            return torch.stack(terms).sum().sqrt() if terms else reference.new_zeros(())
        cn,an=norm(clean),norm(augmented)
        if not torch.isfinite(cn) or not torch.isfinite(an):raise ValueError('Nonfinite gradient')
        scale=(cn/an.clamp_min(1e-20)).clamp(max=1).detach()
        for i in ids:
            c,a=clean[i],augmented[i]
            if c is None and a is None:continue
            output[i]=(torch.zeros_like(a) if c is None else c)+weight*scale*(torch.zeros_like(c) if a is None else a)
        stats[group]={'clean_norm':float(cn),'augmentation_norm':float(an),'augmentation_scale':float(scale)}
    return output,stats
