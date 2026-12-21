"""View-local optimization safeguards; these do not replace measured retention gates."""
import torch
from tape_precision_guard import protected_gradients


def groups_for_views(parameters, adapters):
    groups=[]
    for adapter in adapters:
        ids={id(p) for p in adapter.parameters()}
        groups.append([i for i,p in enumerate(parameters) if id(p) in ids])
    if sorted(i for group in groups for i in group)!=list(range(len(parameters))):
        raise ValueError('View parameter groups must be a disjoint complete partition')
    return groups


def mask_view_gradients(gradients, groups, active):
    if not active or any(i<0 or i>=len(groups) for i in active):raise ValueError('Invalid active views')
    allowed={j for i in active for j in groups[i]}
    return [g if i in allowed or g is None else torch.zeros_like(g) for i,g in enumerate(gradients)]


def view_protected_gradients(clean, auxiliary, groups):
    result=[None]*len(clean);stats={}
    for view,ids in enumerate(groups):
        values,report=protected_gradients([clean[i] for i in ids],[auxiliary[i] for i in ids],cap=1.)
        for i,value in zip(ids,values):result[i]=value
        stats[f'view_{view}']=report
    return result,stats


@torch.no_grad()
def project_optimizer_step(parameters, before, clean_gradients, groups):
    """Remove Adam step components that increase a branch's linearized clean loss.

Raw-gradient projection alone is not preserved by Adam's preconditioner.
This is a first-order safeguard, NOT a guarantee for full nonlinear losses.
"""
    report={}
    for view,ids in enumerate(groups):
        usable=[i for i in ids if clean_gradients[i] is not None]
        if not usable:continue
        delta=[parameters[i]-before[i] for i in usable]
        dot=sum((d*clean_gradients[i]).sum() for d,i in zip(delta,usable))
        norm=sum(clean_gradients[i].square().sum() for i in usable)
        if not torch.isfinite(dot) or not torch.isfinite(norm):raise ValueError('Nonfinite optimizer step')
        coefficient=dot.clamp_min(0)/norm.clamp_min(1e-20)
        for d,i in zip(delta,usable):parameters[i].copy_(before[i]+d-coefficient*clean_gradients[i])
        after=sum(((parameters[i]-before[i])*clean_gradients[i]).sum() for i in usable)
        report[f'view_{view}_update_dot_before']=float(dot)
        report[f'view_{view}_update_dot_after']=float(after)
    return report


def variation_family(spec):
    if spec['split']=='dev':return 'unseen_combined'
    neutral=dict(gain=1.,gamma=1.,contrast=1.,dx=0,dy=0,warmth=0.,gradient=0.)
    g,w=spec['global_view'],spec['wrist_view']
    if w==neutral:return 'global_shift' if g['dx'] or g['dy'] else 'global_light'
    if g==neutral:return 'wrist_shift' if w['dx'] or w['dy'] else 'wrist_light'
    return 'train_combined'


def isolated_schedule(transforms, step):
    # Prioritize the measured dominant error: global image-plane displacement.
    family=('global_shift','global_shift','global_shift','global_light','wrist_light')[step%5]
    candidates=[i for i,spec in enumerate(transforms) if spec['split']=='train' and variation_family(spec)==family]
    if not candidates:raise ValueError('Missing isolated training variants: '+family)
    return candidates,(1,) if family.startswith('wrist') else (0,),family
