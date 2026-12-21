"""Timing-aware SpatialTapeWAM; base frozen by default at construction.

Explicit offline fine-tuners may unfreeze selected base groups. This module
contains no robot I/O and does not authorize checkpoint execution.
"""
import torch
from torch import nn


class TimeAwareTapePolicy(nn.Module):
    def __init__(self, base, width=64):
        super().__init__()
        self.base=base
        for p in base.parameters():p.requires_grad_(False)
        h=base.hidden
        self.adapter=nn.Sequential(nn.Linear(2*h+12+7,width),nn.SiLU(),nn.Linear(width,h))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, visual, state, task, spatial, timing, *, context_residual=None):
        if timing.shape != (*visual.shape[:2],7) or not torch.isfinite(timing).all() or (timing<0).any():
            raise ValueError('Explicit finite nonnegative timestamp features required')
        # Forward manually so timing influences BOTH action-conditioned dynamics
        # and the action head. Gradient eligibility is set by the caller's
        # explicit offline training configuration, not by this forward pass.
        b=self.base
        residual=torch.stack([b.spatial_observation_adapter[i](spatial[:,:,i].flatten(2)) for i in range(2)],2)
        context=b.task_context(visual+residual,state,task)
        x=torch.cat((visual.flatten(2),state,timing),-1)
        # Zero metadata is the legacy nominal path, exactly unchanged even after
        # training. Real timestamped nominal data must ALSO be separately audited.
        gate=timing[..., [0,1,3,4,6]].amax(-1,keepdim=True).clamp(0,1)
        context=context+(self.adapter(x)*gate).mean(1)
        # Opt-in offline execution-memory candidate. Legacy calls are unchanged.
        if context_residual is not None:
            if context_residual.shape != context.shape or not torch.isfinite(context_residual).all():
                raise ValueError('Invalid execution-memory context')
            context=context+context_residual
        current=state[:,-1,None]
        seed=b.bound_action(current+b.anchor(context).reshape(-1,b.horizon,12))
        imagined=b.world(visual,state,task,seed,context)
        innovation=(imagined['future'][:,:,0]-visual[:,-1,0,None]).mean(1)
        conditioned=b.feedback_norm(context+b.world_feedback(innovation))
        out=dict(condition=conditioned,context=context,current=current,seed=seed,
                 anchor=b.bound_action(current+b.anchor(conditioned).reshape(-1,b.horizon,12)),**imagined)
        return b.flow_prediction(out),out
