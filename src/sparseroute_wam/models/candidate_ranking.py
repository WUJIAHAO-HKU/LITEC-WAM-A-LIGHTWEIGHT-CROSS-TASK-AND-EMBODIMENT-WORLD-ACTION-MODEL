"""Action-conditioned world-model scores for closed-loop candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class WorldScoreConfig:
    """Frozen, target-free weights used by the online candidate selector."""

    reward_weight: float = 2.0
    done_weight: float = 1.0
    gripper_consistency_weight: float = 0.25
    smoothness_weight: float = 0.02
    magnitude_weight: float = 0.005


class WorldCandidateRanker(nn.Module):
    """Small scorer over the frozen action-conditioned dynamics features."""

    def __init__(self, hidden: int, horizon: int) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.horizon = int(horizon)
        ranker_hidden = max(self.hidden // 2, 64)
        self.step_score = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, ranker_hidden),
            nn.SiLU(),
            nn.Linear(ranker_hidden, 1),
        )
        self.temporal_logits = nn.Parameter(torch.zeros(self.horizon))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[-2:] != (
            self.horizon,
            self.hidden,
        ):
            raise ValueError("features must have shape [B,N,H,D]")
        step_scores = self.step_score(features).squeeze(-1)
        temporal_weights = self.temporal_logits.softmax(dim=0)
        return (step_scores * temporal_weights).sum(dim=-1)


def world_candidate_features(
    model,
    context: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    """Return frozen action-conditioned sparse-dynamics features [B,N,H,D]."""

    if candidates.ndim != 4:
        raise ValueError("candidates must have shape [B,N,H,A]")
    batch, count, horizon, action_dim = candidates.shape
    if context.shape[0] != batch:
        raise ValueError("context/candidate batch mismatch")
    if horizon != model.horizon or action_dim != model.action_dim:
        raise ValueError("candidate action shape does not match model")
    expanded_context = context[:, None, None, :].expand(
        -1, count, horizon, -1
    )
    value = (
        expanded_context
        + model.action_encoder(candidates)
        + model.step_embedding[None, None]
    )
    flat = value.reshape(batch * count, horizon, -1)
    flat, _, _, _ = model.dynamics(flat)
    return flat.reshape(batch, count, horizon, -1)


def score_with_ranker(
    model,
    ranker: WorldCandidateRanker,
    context: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    return ranker(world_candidate_features(model, context, candidates))


def score_action_candidates(
    model,
    context: torch.Tensor,
    candidates: torch.Tensor,
    config: WorldScoreConfig = WorldScoreConfig(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Score normalized action chunks using only model predictions.

    Args:
        model: ``SparseRouteWAM`` instance.
        context: Context tensor shaped ``[B, D]``.
        candidates: Candidate chunks shaped ``[B, N, H, A]``.

    Returns:
        Total scores shaped ``[B, N]`` and detached diagnostic components.

    The score deliberately excludes expert actions, simulator state, rewards,
    success labels, and target images.  It is therefore safe to use online.
    """

    if candidates.ndim != 4:
        raise ValueError("candidates must have shape [B,N,H,A]")
    batch, count, horizon, action_dim = candidates.shape
    if context.shape[0] != batch:
        raise ValueError("context/candidate batch mismatch")
    if horizon != model.horizon or action_dim != model.action_dim:
        raise ValueError("candidate action shape does not match model")

    expanded_context = context[:, None, :].expand(-1, count, -1).reshape(
        batch * count, -1
    )
    flat_candidates = candidates.reshape(batch * count, horizon, action_dim)
    prediction = model.predict_world(expanded_context, flat_candidates)
    event_probability = prediction["event_logits"].float().sigmoid().reshape(
        batch, count, horizon, 3
    )

    # LIBERO event channels are reward, done, and gripper-closed.  Prefer
    # candidates whose predicted reward/done probability rises anywhere in
    # the short horizon.  max() avoids rewarding a candidate merely for
    # repeating a weak terminal probability at every step.
    reward = event_probability[..., 0].amax(dim=-1)
    done = event_probability[..., 1].amax(dim=-1)

    expected_closed = (candidates[..., 6] > 0).to(event_probability.dtype)
    gripper_consistency = -F.binary_cross_entropy(
        event_probability[..., 2], expected_closed, reduction="none"
    ).mean(dim=-1)

    if horizon > 1:
        smoothness = candidates[..., 1:, :6].sub(
            candidates[..., :-1, :6]
        ).square().mean(dim=(-1, -2))
    else:
        smoothness = candidates.new_zeros((batch, count), dtype=torch.float32)
    magnitude = candidates[..., :6].float().square().mean(dim=(-1, -2))

    total = (
        config.reward_weight * reward
        + config.done_weight * done
        + config.gripper_consistency_weight * gripper_consistency
        - config.smoothness_weight * smoothness
        - config.magnitude_weight * magnitude
    )
    diagnostics = {
        "reward": reward.detach(),
        "done": done.detach(),
        "gripper_consistency": gripper_consistency.detach(),
        "smoothness": smoothness.detach(),
        "magnitude": magnitude.detach(),
    }
    return total, diagnostics
