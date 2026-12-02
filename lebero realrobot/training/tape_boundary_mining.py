"""Focus on raw boundary errors using real demonstration actions only."""
import torch


def boundary_excess(prediction, margin_native=.05):
    if prediction.ndim != 3 or prediction.shape[-1] != 12:
        raise ValueError('Expected B x H x 12 actions')
    if not 0 <= margin_native <= 5 or not torch.isfinite(prediction).all():
        raise ValueError('Invalid prediction or inward training margin')
    scale=prediction.new_tensor([100]*5+[50]+[100]*5+[50])
    return torch.relu((prediction.abs()-1)*scale+margin_native)


def real_label_boundary_loss(prediction, recorded_target, margin_native=.05):
    """Near-limit joints are fitted to recorded actions, NOT fabricated targets.

    No prediction/label is clipped. The detached mask selects coordinates only;
    the gradient minimizes their actual native-unit squared imitation error.
    """
    if recorded_target.shape != prediction.shape or not torch.isfinite(recorded_target).all():
        raise ValueError('Invalid recorded action target')
    mask=(boundary_excess(prediction,margin_native)>0).detach()
    scale=prediction.new_tensor([100]*5+[50]+[100]*5+[50])
    error=((prediction-recorded_target)*scale).square()
    return (error*mask).sum()/mask.sum().clamp_min(1)


def select_hard_indices(prediction, limit=64, margin_native=.05):
    if not isinstance(limit,int) or limit<=0:
        raise ValueError('Positive integer limit required')
    severity=boundary_excess(prediction,margin_native).amax((1,2))
    ranked=torch.argsort(severity,descending=True,stable=True)
    return ranked[severity[ranked]>0][:limit].tolist()


def retained_hard_batch(previous, current, limit, rng):
    """Keep repaired contexts in replay instead of dropping them at zero error."""
    if not isinstance(limit,int) or limit<=0:
        raise ValueError('Positive integer limit required')
    pool=list(dict.fromkeys([*previous,*current]))
    chosen=list(dict.fromkeys(current))[:max(1,limit//2)]
    available=[pair for pair in pool if pair not in chosen]
    count=min(limit-len(chosen),len(available))
    if count:
        chosen.extend(available[int(i)] for i in rng.choice(len(available),size=count,replace=False))
    return pool,chosen
