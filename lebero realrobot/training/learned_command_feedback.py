"""Offline-only residual conditioning from a frozen policy's proposed-action future.

The last projection starts at zero, not the complete MLP. No action labels,
future measurements, episode IDs, or robot I/O enter this inference module.
"""
import torch
from torch import nn


def feedback_features(out, forecast, state, timing):
    # Keep both camera streams. This is a predicted difference, NOT an oracle.
    delta = (forecast['future'] - out['future']).mean(1).flatten(1)
    return torch.cat((delta, out['condition'], state[:, -1], timing.flatten(1)), -1)


class LearnedCommandFeedback(nn.Module):
    def __init__(self, input_dim, hidden_dim, rank=32, bound=.1, architecture='mlp'):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.rank, self.bound = rank, bound
        if architecture not in ('mlp', 'gated_future'):
            raise ValueError(architecture)
        self.architecture = architecture
        self.register_buffer('mean', torch.zeros(input_dim))
        self.register_buffer('std', torch.ones(input_dim))
        if architecture == 'mlp':
            self.net = nn.Sequential(nn.Linear(input_dim, rank), nn.SiLU(), nn.Linear(rank, hidden_dim))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.future_projection = nn.Linear(2 * hidden_dim, rank, bias=False)
            self.context_gate = nn.Linear(input_dim - 2 * hidden_dim, rank)
            self.output = nn.Linear(rank, hidden_dim, bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self, features):
        if self.architecture == 'mlp':
            normalized = ((features - self.mean) / self.std).clamp(-8, 8)
            value = self.net(normalized)
        else:
            n = 2 * self.hidden_dim
            # No centering and no bias in the future branch: zero future
            # difference remains an exact zero correction AFTER training too.
            future = (features[:, :n] / self.std[:n]).clamp(-8, 8)
            context = ((features[:, n:] - self.mean[n:]) / self.std[n:]).clamp(-8, 8)
            value = self.output(torch.tanh(self.future_projection(future)) * torch.sigmoid(self.context_gate(context)))
        return self.bound * torch.tanh(value)

    def action(self, policy, condition, current, features, enabled=True):
        # Do not apply another LayerNorm: that would break initial identity.
        changed = condition + self(features) if enabled else condition
        return policy.base.flow_prediction(dict(condition=changed, current=current))


def predict_with_learned_feedback(policy, adapter, visual, state, task, spatial,
                                  timing, *, enabled=True, paired_forecast=False):
    initial, out = policy(visual, state, task, spatial, timing)
    if enabled:
        forecast = policy.base.world(visual, state, task, initial, out['context'])
        features = feedback_features(out, forecast, state, timing)
        action = adapter.action(policy, out['condition'], out['current'], features)
    else:
        action, forecast = initial, None
    paired = policy.base.world(visual, state, task, action, out['context']) if paired_forecast else None
    return action, dict(initial_action=initial, feedback_world=forecast, paired_world=paired,
                        feedback_action=initial, final_action=action,
                        execution_authorized=False, robot_commands_sent=False)
