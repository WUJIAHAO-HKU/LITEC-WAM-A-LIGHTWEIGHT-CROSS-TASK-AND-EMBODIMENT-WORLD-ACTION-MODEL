"""Supervision of recorded action progression; no controller or hardware code."""
import torch
import torch.nn.functional as F

BODY = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]


def progression_losses(pred, following, target, following_target):
    if pred.shape != target.shape or following.shape != pred.shape or pred.shape[1:] != (8, 12):
        raise ValueError('Expected paired [batch,8,12] trajectories')
    if not torch.allclose(target[:, 1:], following_target[:, :-1], atol=1e-6, rtol=0):
        raise ValueError('Adjacent labels must be from the same episode at t and t+1')
    scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
    p, n, y, yn = [v*scale for v in (pred, following, target, following_target)]
    # Match real increments, NOT a minimum speed or an invented forward action.
    delta = F.smooth_l1_loss(p[:, 1:]-p[:, :-1], y[:, 1:]-y[:, :-1], beta=.2)
    replan = F.smooth_l1_loss(n[:, 0]-p[:, 0], yn[:, 0]-y[:, 0], beta=.2)
    overlap = F.smooth_l1_loss(p[:, 1:], n[:, :-1], beta=.2)
    return dict(delta=delta, replan=replan, overlap=overlap)


@torch.no_grad()
def progression_metrics(pred, target, left, right):
    scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
    p, y = pred*scale, target*scale
    true_change = (y[right, 0]-y[left, 0])[:, BODY]
    predicted_change = (p[right, 0]-p[left, 0])[:, BODY]
    moving = true_change.abs() > .5
    within = (p[:, 1:]-p[:, :-1]) - (y[:, 1:]-y[:, :-1])
    return dict(command_increment_mae=float(within[..., BODY].abs().mean()),
        adjacent_first_delta_mae=float((predicted_change-true_change).abs().mean()),
        overlap_mae=float((p[left, 1:]-p[right, :-1]).abs().mean()),
        moving_joint_pairs=int(moving.sum()),
        moving_delta_mae=float((predicted_change-true_change).abs()[moving].mean()) if moving.any() else None,
        moving_sign_agreement=float((predicted_change*true_change>0)[moving].float().mean()) if moving.any() else None,
        scope='Teacher-forced recorded histories. NOT closed-loop progress or physical success.')
