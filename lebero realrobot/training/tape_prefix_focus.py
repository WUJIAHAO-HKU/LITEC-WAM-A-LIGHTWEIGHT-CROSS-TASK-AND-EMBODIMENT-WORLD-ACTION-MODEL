"""Supervise recorded future actions, optionally through step 8, with gated re-observation."""
import torch
import torch.nn.functional as F

BODY=[0,1,2,3,4,6,7,8,9,10]


def prefix_focus_loss(pred,fresh,target,fresh_target,offset,*,max_offset=3):
    if pred.shape!=target.shape or fresh.shape!=pred.shape or fresh_target.shape!=pred.shape or pred.shape[1:]!=(8,12):
        raise ValueError('Expected matching [B,8,12] chunks')
    if max_offset not in (3,7) or offset.shape!=(len(pred),) or offset.dtype!=torch.long or bool(((offset<1)|(offset>max_offset)).any()):
        raise ValueError('Offsets must be supported integer future steps')
    ix=torch.arange(len(pred),device=pred.device)
    if not torch.allclose(target[ix,offset],fresh_target[:,0],atol=1e-6,rtol=0):
        raise ValueError('Targets must refer to the identical recorded command')
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
    p,y=pred*scale,target*scale
    old=p[ix,offset];truth=y[ix,offset];teacher=(fresh[:,0]*scale).detach()
    # Ground truth is always the primary target. Use a new prediction as a
    # secondary teacher only where it is closer to truth AND below 0.75 unit.
    teacher_error=(teacher-truth).abs()
    eligible=(teacher_error<(old.detach()-truth).abs()) & (teacher_error<.75)
    loss=F.smooth_l1_loss(old,teacher,beta=.2,reduction='none')
    distill=(loss*eligible).sum()/eligible.sum().clamp_min(1)
    supervised=F.smooth_l1_loss(p[:,1:max_offset+1],y[:,1:max_offset+1],beta=.2)
    return dict(supervised=supervised,distill=distill,eligible_fraction=eligible.float().mean())


def multistep_tail_loss(pred,target):
    """Recorded-target loss with later-step weights and hardest-window emphasis.

    Never smooth real reversals or prescribe a minimum movement. Slot zero has
    no direct additional gradient; it remains supervised by the base objective.
    """
    if pred.shape!=target.shape or pred.ndim!=3 or pred.shape[1:]!=(8,12) or len(pred)==0:
        raise ValueError('Expected nonempty aligned [B,8,12] chunks')
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite multistep labels or predictions')
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
    error=(pred[:,1:]-target[:,1:])*scale
    weights=pred.new_tensor([1.,1.,1.,1.2,1.4,1.6,1.8])
    per_window=(F.smooth_l1_loss(error,torch.zeros_like(error),beta=.2,reduction='none').mean(-1)*weights).sum(-1)/weights.sum()
    hard=per_window.topk(max(1,(len(pred)+3)//4)).values.mean()
    return per_window.mean()+.5*hard


@torch.no_grad()
def multistep_tail_metrics(pred,target):
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
    e=(pred-target).abs()*scale;tail=e[:,1:]
    return dict(tail_mae=float(tail.mean()),tail_p95=float(torch.quantile(tail.flatten(),.95)),
        tail_p99=float(torch.quantile(tail.flatten(),.99)),tail_max=float(tail.max()),
        per_step_mae=e.mean((0,2)).tolist(),per_joint_tail_mae=tail.mean((0,1)).tolist())


@torch.no_grad()
def prefix_focus_metrics(pred,target,state,left,right,offset,limits):
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
    old=pred[left,offset]*scale;fresh=pred[right,0]*scale;q=state[right,-1]*scale
    old_delta=old-q;new_delta=fresh-q
    opposite=(old_delta*new_delta<0)&(old_delta.abs()>.25)&(new_delta.abs()>.25)
    different=(old-fresh).abs()>.5*limits
    rejected=(opposite[:,BODY]|different[:,BODY]).any(-1)
    return dict(pairs=len(left),rejected=int(rejected.sum()),
        disagreement_mae=float((old-fresh)[:,BODY].abs().mean()),
        future_body_mae=float(((old-target[right,0]*scale)[:,BODY]).abs().mean()),
        prefix_mae=float(((pred[:,1:4]-target[:,1:4])*scale).abs().mean()),
        scope='Same-recorded-target conflict proxy. No transport or time-interpolation check; no rollout.')
