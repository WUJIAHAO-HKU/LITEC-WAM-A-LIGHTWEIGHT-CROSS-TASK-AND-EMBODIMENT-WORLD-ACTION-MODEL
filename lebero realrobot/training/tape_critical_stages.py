"""Offline-only critical-stage weighting. Ground truth is never modified."""
import torch
import torch.nn.functional as F

SCALE = [100]*5+[50]+[100]*5+[50]


def stage_masks(pairs, episodes, spec, target):
    if len(pairs) != len(target) or target.shape[1:] != (8, 12):
        raise ValueError('Unaligned pairs/targets')
    names = sorted({k for e in spec['episodes'].values() for k in e})
    result = {}
    for name in names:
        flags = []
        for e,t in pairs:
            lo,hi = spec['episodes'][episodes[e]['recording']][name]
            if not 0 <= lo < hi: raise ValueError('Invalid stage interval')
            flags.append(lo <= t < hi)
        result[name] = torch.tensor(flags, device=target.device, dtype=torch.bool)
    # Command transitions, NOT gap-to-measured position and NOT contact labels.
    delta = (target[:,1:]-target[:,:-1])*target.new_tensor(SCALE)
    result['gripper_closing_transition'] = (delta[:,:,[5,11]] < -1.).any((1,2))
    result['gripper_opening_transition'] = (delta[:,:,[5,11]] > 1.).any((1,2))
    result['bimanual_motion_command'] = ((delta[:,:,:5].abs().amax((1,2)) > 1.) &
                                        (delta[:,:,6:11].abs().amax((1,2)) > 1.))
    result['startup'] = torch.tensor([t < min(spec['episodes'][episodes[e]['recording']]['approach_grasp'][0], 65)
                                      for e,t in pairs], device=target.device)
    return result


def critical_loss(pred, target, masks, *, peak_weight=0.):
    if pred.shape != target.shape or pred.shape[1:] != (8,12):
        raise ValueError('Unaligned action chunks')
    residual = (pred-target)*pred.new_tensor(SCALE)
    element = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.2, reduction='none')
    losses = []
    for name,mask in masks.items():
        if mask.shape != (len(pred),): raise ValueError('Unaligned stage mask')
        if not mask.any(): continue
        e = element[mask]
        if name.startswith('gripper_'): e = e[:,:,[5,11]]
        per = e.mean((1,2)) + .5*e[:,:2].mean((1,2))
        if peak_weight:
            if not 0<=peak_weight<=10:raise ValueError('Invalid peak weight')
            flat=e.flatten(1)
            per=per+peak_weight*flat.topk(min(4,flat.shape[1]),dim=1).values.mean(1)
        # CVaR-like emphasis on hard WINDOWS rather than forcing arbitrary motion.
        losses.append(per.mean() + .5*per.topk(max(1,(len(per)+3)//4)).values.mean())
    return torch.stack(losses).mean() if losses else pred.sum()*0


@torch.no_grad()
def stage_metrics(pred, target, masks):
    error = (pred-target).abs()*pred.new_tensor(SCALE)
    result = {}
    for name,mask in masks.items():
        if not mask.any(): continue
        e=error[mask]
        result[name]=dict(windows=int(mask.sum()), first_mae=float(e[:,0].mean()),
            chunk_mae=float(e.mean()), tail_mae=float(e[:,1:].mean()),
            p95=float(e.flatten().quantile(.95)), p99=float(e.flatten().quantile(.99)),
            maximum=float(e.max()), gripper_mae=float(e[:,:,[5,11]].mean()),
            gripper_max=float(e[:,:,[5,11]].max()),
            per_step_mae=e.mean((0,2)).tolist())
    return result
