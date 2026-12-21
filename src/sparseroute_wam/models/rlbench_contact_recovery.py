"""Tiny task-routed contact recovery head for RLBench EI-WAM.

The shared world model and the existing RLBench embodiment adapter stay
immutable.  This module consumes their context latent together with the
nominal route action and six observable controller features, then predicts a
bounded residual action, manipulation phase, and whether recovery is needed.
"""

from __future__ import annotations

import torch
from torch import nn


class RLBenchContactRecoveryAdapter(nn.Module):
    """Low-rank, task-sparse residual controller with a strict no-op start."""

    def __init__(
        self,
        context_dim: int,
        *,
        task_count: int = 15,
        action_dim: int = 7,
        route_feature_dim: int = 6,
        rank: int = 16,
        phase_classes: int = 5,
        recovery_horizon: int = 1,
        sequence_gripper: bool = False,
        max_translation_residual_m: float = 0.03,
        max_rotation_residual_rad: float = 0.15,
    ) -> None:
        super().__init__()
        if min(context_dim, task_count, action_dim, route_feature_dim, rank) < 1:
            raise ValueError("contact-recovery dimensions must be positive")
        if action_dim != 7:
            raise ValueError("contact recovery expects the unified 7-D latent action")
        if phase_classes < 2:
            raise ValueError("contact recovery requires at least two phase classes")
        if not 1 <= recovery_horizon <= 8:
            raise ValueError("contact recovery horizon must be in [1, 8]")
        if not 0.0 < max_translation_residual_m <= 0.10:
            raise ValueError("translation residual bound must be in (0, 0.10]")
        if not 0.0 < max_rotation_residual_rad <= 0.50:
            raise ValueError("rotation residual bound must be in (0, 0.50]")

        self.context_dim = int(context_dim)
        self.task_count = int(task_count)
        self.action_dim = int(action_dim)
        self.route_feature_dim = int(route_feature_dim)
        self.rank = int(rank)
        self.phase_classes = int(phase_classes)
        self.recovery_horizon = int(recovery_horizon)
        self.sequence_gripper = bool(sequence_gripper)
        self.max_translation_residual_m = float(max_translation_residual_m)
        self.max_rotation_residual_rad = float(max_rotation_residual_rad)

        self.context_down = nn.Linear(context_dim, rank, bias=False)
        self.nominal_down = nn.Sequential(
            nn.Linear(action_dim, rank),
            nn.SiLU(),
        )
        self.route_feature_down = nn.Sequential(
            nn.Linear(route_feature_dim, rank),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(rank * 3, rank),
            nn.SiLU(),
            nn.LayerNorm(rank),
        )

        # Only the selected task row participates in a forward pass.  Adding a
        # task therefore costs rank * output_width parameters and cannot alter
        # any previously learned task row.
        self.task_action_up = nn.Parameter(
            torch.zeros(task_count, rank, recovery_horizon * 6)
        )
        self.task_gripper_up = nn.Parameter(
            torch.zeros(
                task_count,
                rank,
                recovery_horizon if self.sequence_gripper else 1,
            )
        )
        self.task_phase_up = nn.Parameter(
            torch.empty(task_count, rank, phase_classes)
        )
        self.task_recovery_up = nn.Parameter(
            torch.empty(task_count, rank, 1)
        )
        nn.init.normal_(self.task_phase_up, std=0.02)
        nn.init.normal_(self.task_recovery_up, std=0.02)

        residual_scale = torch.tensor(
            [
                max_translation_residual_m,
                max_translation_residual_m,
                max_translation_residual_m,
                max_rotation_residual_rad,
                max_rotation_residual_rad,
                max_rotation_residual_rad,
            ],
            dtype=torch.float32,
        )
        self.register_buffer("residual_scale", residual_scale)

    def _validate(
        self,
        context: torch.Tensor,
        nominal_action: torch.Tensor,
        route_features: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        if context.ndim != 2 or context.shape[-1] != self.context_dim:
            raise ValueError("contact context must have shape Bxcontext_dim")
        batch = context.shape[0]
        if nominal_action.shape != (batch, self.action_dim):
            raise ValueError("nominal action must have shape Bx7")
        if route_features.shape != (batch, self.route_feature_dim):
            raise ValueError("route features have the wrong shape")
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != batch:
            raise ValueError("task index batch mismatch")
        if torch.any(task_index < 0) or torch.any(task_index >= self.task_count):
            raise ValueError("task index is outside the recovery vocabulary")
        return task_index

    def forward(
        self,
        context: torch.Tensor,
        nominal_action: torch.Tensor,
        route_features: torch.Tensor,
        task_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        task_index = self._validate(
            context, nominal_action, route_features, task_index
        )
        low_rank = self.fusion(
            torch.cat(
                (
                    self.context_down(context),
                    self.nominal_down(nominal_action),
                    self.route_feature_down(route_features),
                ),
                dim=-1,
            )
        )
        action_up = self.task_action_up[task_index]
        gripper_up = self.task_gripper_up[task_index]
        phase_up = self.task_phase_up[task_index]
        recovery_up = self.task_recovery_up[task_index]

        residual_sequence = torch.tanh(
            torch.einsum("br,brd->bd", low_rank, action_up)
        ).reshape(-1, self.recovery_horizon, 6) * self.residual_scale.to(
            context.dtype
        )
        residual = residual_sequence[:, 0]
        recovery_action_sequence = residual_sequence.clone()
        recovery_action_sequence[:, 0] = nominal_action[:, :6] + residual
        nominal_gripper_logit = (nominal_action[:, 6] * 2.0 - 1.0) * 4.0
        gripper_delta = torch.einsum(
            "br,brd->bd", low_rank, gripper_up
        )
        gripper_logits_sequence = nominal_gripper_logit[:, None] + gripper_delta
        if not self.sequence_gripper:
            gripper_logits_sequence = gripper_logits_sequence.expand(
                -1, self.recovery_horizon
            )
        gripper_logit = gripper_logits_sequence[:, 0]
        corrected_action = torch.cat(
            (nominal_action[:, :6] + residual, gripper_logit[:, None]), dim=-1
        )
        return {
            "corrected_action": corrected_action,
            "continuous_residual": residual,
            "continuous_residual_sequence": residual_sequence,
            "recovery_action_sequence": recovery_action_sequence,
            "gripper_logit": gripper_logit,
            "gripper_logits_sequence": gripper_logits_sequence,
            "sequence_gripper": self.sequence_gripper,
            "phase_logits": torch.einsum(
                "br,brd->bd", low_rank, phase_up
            ),
            "recovery_logit": torch.einsum(
                "br,brd->bd", low_rank, recovery_up
            ).squeeze(-1),
            "low_rank": low_rank,
        }

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        task_sparse = sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if name.startswith("task_")
        )
        return {"total": int(total), "task_sparse": int(task_sparse)}
