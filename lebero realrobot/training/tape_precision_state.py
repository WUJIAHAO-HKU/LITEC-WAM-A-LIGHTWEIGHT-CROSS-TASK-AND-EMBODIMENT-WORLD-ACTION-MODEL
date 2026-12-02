"""Serializable action-led scheduler and full RNG state for offline training."""
from dataclasses import asdict, dataclass
import random

import numpy as np
import torch


@dataclass
class ActionPlateau:
    lr: float = 3e-6
    patience: int = 4
    relative: float = .003
    min_steps: int = 12000
    max_reductions: int = 2
    best_action: tuple | None = None
    best_loss: float | None = None
    action_bad: int = 0
    loss_bad: int = 0
    reductions: int = 0

    def update(self, step, score, loss):
        score = tuple(score)
        meaningful = (self.best_action is None or score[0] < self.best_action[0]
            or (score[0] == self.best_action[0] and score[1] < self.best_action[1]*(1-self.relative)))
        if meaningful:
            self.best_action = score
            self.action_bad = 0
        else:
            self.action_bad += 1
        if self.best_loss is None or loss < self.best_loss*(1-self.relative):
            self.best_loss = loss
            self.loss_bad = 0
        else:
            self.loss_bad += 1
        reduce = self.action_bad >= self.patience and self.reductions < self.max_reductions
        if reduce:
            self.lr *= .5
            self.reductions += 1
            self.action_bad = 0
        # Loss does not delay LR reduction, but prevents a premature convergence claim.
        stop = (step >= self.min_steps and self.reductions == self.max_reductions
            and self.action_bad >= self.patience and self.loss_bad >= self.patience)
        return {'lr_reduced': reduce, 'plateau_stop': stop}

    def state_dict(self):
        return asdict(self)


def capture_rng(rng):
    return {'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'numpy_generator': rng.bit_generator.state,
        'numpy_global': np.random.get_state(), 'python': random.getstate()}


def restore_rng(state, rng):
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if not torch.cuda.is_available():
            raise RuntimeError('Cannot exactly restore CUDA training state on CPU')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])
    rng.bit_generator.state = state['numpy_generator']
    np.random.set_state(state['numpy_global'])
    random.setstate(state['python'])
