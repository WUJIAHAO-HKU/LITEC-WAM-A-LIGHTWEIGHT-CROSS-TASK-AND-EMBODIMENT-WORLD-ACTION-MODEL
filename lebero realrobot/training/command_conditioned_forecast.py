"""Recompute world predictions using the supplied sent-command prefix.

Offline interface only. Does not issue commands, alter action proposals, infer
contact success, or claim SDK transmission means physical completion.
"""
import torch


@torch.no_grad()
def forecast_command_prefix(policy,visual,state,task,context,command_prefix_native):
    base=policy.base
    u=command_prefix_native
    if u.ndim!=3 or u.shape[0]!=visual.shape[0] or u.shape[2]!=12 or not 1<=u.shape[1]<=base.horizon:
        raise ValueError('Expected B x known_prefix_length x 12 native commands')
    if u.device!=visual.device or not torch.isfinite(u).all():raise ValueError('Invalid command tensor')
    offset=u.new_tensor([0]*5+[50]+[0]*5+[50]);scale=u.new_tensor([100]*5+[50]+[100]*5+[50])
    normalized=(u-offset)/scale
    if (normalized.abs()>1+1e-6).any():raise ValueError('Sent command outside native domain')
    known=u.shape[1]
    actions=torch.cat((normalized,normalized[:,-1:].expand(-1,base.horizon-known,-1)),1)
    # World implementation has causal action prefixes; unknown suffix is a
    # stated hold-last-command scenario, never a claimed transmitted trajectory.
    prediction=base.world(visual,state,task,actions,context)
    return dict(forecast=prediction,conditioned_native_actions=actions*scale+offset,
        valid_command_prefix=torch.arange(base.horizon,device=u.device)<known,
        tail_assumption='Hold last supplied command; suffix NOT observed/executed evidence',
        actuator_completion_verified=False,robot_commands_sent=False)
