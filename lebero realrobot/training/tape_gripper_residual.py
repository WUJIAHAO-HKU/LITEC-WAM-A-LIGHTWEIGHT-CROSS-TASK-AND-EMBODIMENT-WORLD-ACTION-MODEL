"""Offline experiment: frozen world-action policy with an isolated gripper residual.

No motor/camera imports. No recorded future, phase label, or frame index is an input.
"""
import torch
from torch import nn


ARM_INDICES = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]


def causal_features(out, state, timing):
    return torch.cat((out['context'], out['condition'], state.flatten(1), timing.flatten(1)), -1)


def timing_gate(timing):
    return timing[..., [0, 1, 3, 4, 6]].amax((1, 2)).clamp(0, 1)


class GripperResidual(nn.Module):
    def __init__(self, dimension, horizon, width=64, max_native=2.):
        super().__init__()
        self.horizon = horizon
        self.max_native = max_native
        self.register_buffer('mean', torch.zeros(dimension))
        self.register_buffer('std', torch.ones(dimension))
        self.head = nn.Sequential(nn.Linear(dimension, width), nn.SiLU(), nn.Linear(width, horizon * 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, baseline, features, gate):
        delta = self.head((features - self.mean) / self.std).reshape(-1, self.horizon, 2)
        delta = self.max_native * torch.tanh(delta) * gate[:, None, None]
        result = baseline.clone()
        # The two grippers use a 50-unit normalized-to-native scale.
        result[..., [5, 11]] = baseline[..., [5, 11]] + delta / 50.
        return result


class IsolatedGripperPolicy(nn.Module):
    def __init__(self, parent, residual):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.residual = residual

    def forward(self, visual, state, task, spatial, timing):
        with torch.no_grad():
            baseline, out = self.parent(visual, state, task, spatial, timing)
            features = causal_features(out, state, timing)
        return self.residual(baseline, features, timing_gate(timing)), out
