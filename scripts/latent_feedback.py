"""Lightweight latent-imagination feedback for SparseRoute-WAM.

The shared WAM remains frozen.  A proposal action chunk is imagined once by
the sparse dynamics and a small residual head uses the resulting latent to
correct that proposal.  RGB decoding is deliberately excluded from the
control path.
"""

from __future__ import annotations

import torch
from torch import nn


class LatentFeedbackHead(nn.Module):
    """Parameter-bounded residual action corrector (about 0.21M at H=776)."""

    def __init__(
        self,
        hidden: int,
        horizon: int,
        action_dim: int,
        bottleneck: int = 128,
        max_delta: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.bottleneck = int(bottleneck)
        self.max_delta = float(max_delta)
        flat = self.horizon * self.action_dim
        self.context_norm = nn.LayerNorm(self.hidden, elementwise_affine=False)
        self.world_norm = nn.LayerNorm(self.hidden, elementwise_affine=False)
        self.proposal_norm = nn.LayerNorm(flat, elementwise_affine=False)
        self.net = nn.Sequential(
            nn.Linear(self.hidden * 2 + flat, self.bottleneck),
            nn.SiLU(),
            nn.Linear(self.bottleneck, flat),
        )
        # Exact baseline behaviour before adaptation, while the final layer
        # receives gradients immediately. Earlier layers start learning on the
        # second optimizer step.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        context: torch.Tensor,
        imagined_latent: torch.Tensor,
        proposal: torch.Tensor,
    ) -> torch.Tensor:
        batch = proposal.shape[0]
        flat = proposal.reshape(batch, -1)
        features = torch.cat(
            (
                self.context_norm(context),
                self.world_norm(imagined_latent),
                self.proposal_norm(flat),
            ),
            dim=-1,
        )
        delta = self.max_delta * torch.tanh(self.net(features))
        # Do not clamp the full proposal here: zero-initialized feedback must be
        # bitwise equivalent to the frozen baseline for a valid paired control.
        return (flat + delta).reshape_as(proposal)


class WorldInnovationHead(nn.Module):
    """Second-stage correction driven only by sparse world-model innovation."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        horizon: int,
        action_dim: int,
        bottleneck: int = 128,
        max_delta: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.experts = int(experts)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.bottleneck = int(bottleneck)
        self.max_delta = float(max_delta)
        feature_dim = self.hidden + self.experts + 3
        flat = self.horizon * self.action_dim
        self.feature_norm = nn.LayerNorm(feature_dim, elementwise_affine=False)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, self.bottleneck),
            nn.SiLU(),
            nn.Linear(self.bottleneck, flat),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        normalized = self.feature_norm(features)
        # Anchor the residual at the zero-world control.  This makes zeroing
        # only the causal world vector an exact reproduction of the frozen
        # action proposal even after the MLP biases have been trained.
        zero_normalized = self.feature_norm(torch.zeros_like(features))
        residual = self.net(normalized) - self.net(zero_normalized)
        delta = self.max_delta * torch.tanh(residual)
        return actions + delta.reshape_as(actions)


def imagine_latent(model: nn.Module, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Return the pooled sparse-dynamics latent without decoding pixels."""

    value = (
        context[:, None, :]
        + model.action_encoder(actions)
        + model.step_embedding[None]
    )
    value, _, _, _ = model.dynamics(value)
    return value.mean(dim=1)


def feedback_feature(
    model: nn.Module,
    context: torch.Tensor,
    proposal: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Construct the causal latent or a parameter-matched negative control."""

    if mode == "zero":
        # The context-only control is intentionally independent of the world
        # branch and should not pay for an unused dynamics pass at deployment.
        return torch.zeros_like(context)
    latent = imagine_latent(model, context, proposal)
    if mode == "latent":
        return latent
    if mode == "shuffled":
        # Batch size is one during closed-loop deployment. A fixed feature-axis
        # permutation preserves marginal scale but destroys latent semantics.
        return torch.roll(latent, shifts=max(latent.shape[-1] // 3, 1), dims=-1)
    raise ValueError(f"unsupported feedback mode: {mode}")


def world_innovation_feature(
    model: nn.Module,
    context: torch.Tensor,
    actions: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Expose only learned sparse-dynamics innovation and semantic predictions.

    Subtracting the pre-route state prevents the residual head from receiving a
    duplicate context or raw action embedding. Route probabilities and event
    predictions are included because they are explicitly world-supervised.
    """

    before = (
        context[:, None, :]
        + model.action_encoder(actions)
        + model.step_embedding[None]
    )
    after, _, _, route_logits = model.dynamics(before)
    innovation = (after - before).mean(dim=1)
    routes = route_logits.softmax(dim=-1).mean(dim=1)
    events = model.event_head(after).sigmoid().mean(dim=1)
    features = torch.cat((innovation, routes, events), dim=-1)
    if mode == "latent":
        return features
    if mode == "zero":
        return torch.zeros_like(features)
    if mode == "shuffled":
        return torch.roll(features, shifts=max(features.shape[-1] // 3, 1), dims=-1)
    raise ValueError(f"unsupported world innovation mode: {mode}")


def build_from_payload(payload: dict, device: torch.device) -> LatentFeedbackHead:
    config = payload["adapter_config"]
    head = LatentFeedbackHead(
        hidden=int(config["hidden"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        bottleneck=int(config["bottleneck"]),
        max_delta=float(config["max_delta"]),
    ).to(device)
    head.load_state_dict(payload["adapter"], strict=True)
    head.eval()
    return head


def build_world_innovation_from_payload(
    payload: dict, device: torch.device
) -> WorldInnovationHead:
    config = payload["adapter_config"]
    head = WorldInnovationHead(
        hidden=int(config["hidden"]),
        experts=int(config["experts"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        bottleneck=int(config["bottleneck"]),
        max_delta=float(config["max_delta"]),
    ).to(device)
    head.load_state_dict(payload["adapter"], strict=True)
    head.eval()
    return head
