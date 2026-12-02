"""Measured action-retention gates and auxiliary-gradient conflict reduction.

The gradient projection is a local heuristic, not a guarantee under Adam.
Only the explicit full-demonstration evaluation gate can qualify a checkpoint.
"""
import math
import torch

METRICS = ('action_mae', 'first_mae', 'gripper_mae', 'moving_window_mae')


def regression_penalty(prediction, target, reference):
    """Penalize worsening against REAL labels, not disagreement with a teacher.

Improving a formerly wrong reference costs zero. This is not a task label for
unlabelled live images; callers must use recorded demonstration targets only.
"""
    if prediction.shape!=target.shape or target.shape!=reference.shape:
        raise ValueError('Prediction/real-label/reference shape mismatch')
    return torch.relu((prediction-target).abs()-(reference.detach()-target).abs()).mean()


def precision_gate(baseline, current, tolerance=1e-4):
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError('Invalid numerical tolerance')
    if not baseline or set(baseline) != set(current):
        raise ValueError('Evaluation protocol mismatch')
    violations=[]
    for protocol, episodes in baseline.items():
        if not episodes or set(episodes) != set(current[protocol]):
            raise ValueError('Episode mismatch')
        for episode, ref in episodes.items():
            now=current[protocol][episode]
            if ref['windows'] <= 0 or ref['windows'] != now['windows']:
                raise ValueError('Evaluation window count changed')
            for metric in METRICS:
                a,b=float(ref[metric]),float(now[metric])
                if not math.isfinite(a) or not math.isfinite(b) or min(a,b)<0:
                    raise ValueError('Invalid evaluation metric')
                if b>a+tolerance:
                    violations.append({'protocol':protocol,'episode':episode,'metric':metric,
                                       'baseline':a,'current':b,'increase':b-a})
    return {'passed':not violations,'tolerance_native':tolerance,'violations':violations}


def protected_gradients(clean, auxiliary, cap=1.):
    if len(clean)!=len(auxiliary) or not math.isfinite(cap) or cap<=0:
        raise ValueError('Invalid gradient lists or cap')
    ref=next((g for g in [*clean,*auxiliary] if g is not None),None)
    if ref is None:
        raise ValueError('No gradients')
    c=[];a=[]
    for cg,ag in zip(clean,auxiliary):
        if cg is None and ag is None:
            c.append(None);a.append(None);continue
        if cg is not None and ag is not None and cg.shape!=ag.shape:
            raise ValueError('Gradient shape mismatch')
        c.append(torch.zeros_like(ag) if cg is None else cg)
        a.append(torch.zeros_like(cg) if ag is None else ag)
    def dot(x,y):
        return sum(((u*v).sum() for u,v in zip(x,y) if u is not None),ref.new_zeros(()))
    c2=dot(c,c);before=dot(c,a)
    if not torch.isfinite(c2) or not torch.isfinite(before):
        raise ValueError('Nonfinite gradients')
    ratio=torch.minimum(before,ref.new_zeros(()))/c2.clamp_min(1e-20)
    projected=[None if x is None else y-ratio*x for x,y in zip(c,a)]
    a2=dot(projected,projected)
    if not torch.isfinite(a2):raise ValueError('Nonfinite auxiliary norm')
    scale=(cap*c2.sqrt()/a2.sqrt().clamp_min(1e-20)).clamp(max=1).detach()
    combined=[None if x is None else x+scale*y for x,y in zip(c,projected)]
    return combined,{'clean_norm':float(c2.sqrt()),'auxiliary_norm':float(a2.sqrt()),
                     'dot_before':float(before),'dot_after':float(dot(c,projected)),
                     'auxiliary_scale':float(scale)}
