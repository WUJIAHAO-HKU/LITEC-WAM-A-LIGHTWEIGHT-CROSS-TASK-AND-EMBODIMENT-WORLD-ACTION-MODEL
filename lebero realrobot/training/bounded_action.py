"""Opt-in smooth joint-domain parameterization, identical in train and infer.

Identity in [-.98,.98]; C1 tanh tails approach the normalized joint limits.
Preactivations may exceed one, but emitted actions cannot. These are separate
quantities in audits. Domain validity is NOT a claim of correct action direction.
"""
import torch

MODE='identity_tanh_tail_098_v1'
INNER=.98


def bounded_action(raw):
    width=1.-INNER
    tail=raw.sign()*(INNER+width*torch.tanh((raw.abs()-INNER).clamp_min(0)/width))
    return torch.where(raw.abs()<=INNER,raw,tail)


def inverse_bounded_action(target):
    """Exact inverse except exact endpoints, approached to numerical tolerance."""
    if not torch.isfinite(target).all() or (target.abs()>1).any():
        raise ValueError('Action supervision must be finite and inside [-1,1]')
    width=1.-INNER
    ratio=((target.abs()-INNER)/width).clamp(0,1-1e-6)
    tail=target.sign()*(INNER+width*torch.atanh(ratio))
    return torch.where(target.abs()<=INNER,target,tail)


def configure_action_bound(model,mode):
    if mode not in (None,MODE):raise ValueError('Unsupported action parameterization')
    model.action_bound_mode=mode
