"""Embodiment-Isolated SparseRoute-WAM.

The existing LIBERO champion is an immutable backbone.  ARX5 observations and
native joint targets enter through additive, low-rank embodiment modules.  A
native action codec maps ARX5 commands into a common latent plan before flow
matching; this prevents LIBERO Cartesian deltas and ARX5 absolute joints from
sharing a semantically ambiguous output head.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .sparse_joint_wam import ActionFlowHead, SparseRouteWAM


class LowRankResidualAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, rank: int) -> None:
        super().__init__()
        if min(input_dim, output_dim, rank) < 1:
            raise ValueError("adapter dimensions must be positive")
        self.down = nn.Linear(input_dim, rank, bias=False)
        self.up = nn.Linear(rank, output_dim, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / input_dim**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(value)))


class NativeActionCodec(nn.Module):
    """Per-embodiment native action <-> common latent action map."""

    def __init__(self, action_dim: int, latent_dim: int) -> None:
        super().__init__()
        if latent_dim < action_dim:
            raise ValueError("latent action dimension must cover the native action")
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Linear(action_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, action_dim)
        with torch.no_grad():
            self.encoder.weight.zero_()
            self.encoder.bias.zero_()
            self.decoder.weight.zero_()
            self.decoder.bias.zero_()
            identity = torch.eye(action_dim)
            self.encoder.weight[:action_dim].copy_(identity)
            self.decoder.weight[:, :action_dim].copy_(identity)

    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        return self.encoder(actions)

    def decode(self, latent_actions: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent_actions)

    def reconstruction_loss(self, actions: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(self.decode(self.encode(actions)), actions)


class EmbodimentIsolatedSparseRouteWAM(nn.Module):
    """One frozen WAM body with an isolated ARX5 control interface.

    `forward_libero` delegates to the original model without inserting any new
    operation.  Consequently ARX5 optimization cannot alter LIBERO outputs as
    long as the backbone remains frozen.
    """

    def __init__(
        self,
        backbone: SparseRouteWAM,
        *,
        arx5_tasks: int = 4,
        arx5_state_dim: int = 14,
        latent_action_dim: int = 16,
        adapter_rank: int = 16,
        phase_classes: int = 5,
    ) -> None:
        super().__init__()
        if not backbone.use_wrist:
            raise ValueError("EI-WAM requires a dual-view LIBERO backbone")
        self.backbone = backbone
        self.arx5_tasks = int(arx5_tasks)
        self.arx5_state_dim = int(arx5_state_dim)
        self.latent_action_dim = int(latent_action_dim)
        self.adapter_rank = int(adapter_rank)
        self.phase_classes = int(phase_classes)
        self.arx5_flow_loss_weight = 1.0
        self.arx5_anchor_loss_weight = 0.5
        self.arx5_first_step_loss_weight = 0.0
        self.arx5_native_first_step_loss_weight = 0.0
        self.arx5_first_gripper_loss_weight = 0.0
        self.hidden = int(backbone.hidden)
        self.horizon = int(backbone.horizon)
        self.action_dim = 7
        self.freeze_backbone()

        hidden = self.hidden
        self.arx5_view_adapter = LowRankResidualAdapter(hidden * 3, hidden, adapter_rank)
        self.arx5_view_norm = nn.LayerNorm(hidden)
        self.arx5_state_adapter = nn.Sequential(
            nn.Linear(backbone.context_frames * arx5_state_dim, adapter_rank * 4),
            nn.SiLU(),
            nn.Linear(adapter_rank * 4, hidden),
            nn.LayerNorm(hidden),
        )
        self.arx5_task_embedding = nn.Embedding(arx5_tasks, hidden)
        self.arx5_context_adapter = LowRankResidualAdapter(
            hidden * 3, hidden, adapter_rank
        )
        self.arx5_context_norm = nn.LayerNorm(hidden)

        self.arx5_action_codec = NativeActionCodec(self.action_dim, latent_action_dim)
        self.arx5_action_flow = ActionFlowHead(hidden, self.horizon, latent_action_dim)
        self.arx5_action_anchor = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.horizon * latent_action_dim),
        )
        self.arx5_latent_action_projection = nn.Sequential(
            nn.Linear(latent_action_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.arx5_world_adapter = LowRankResidualAdapter(hidden, hidden, adapter_rank)
        self.arx5_phase_head = nn.Linear(hidden, phase_classes)
        self.arx5_gripper_head = nn.Linear(hidden, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the champion in eval mode for its public LIBERO path.  cuDNN 8
        # requires an RNN to use training execution mode when gradients must
        # pass through its inputs, even when all RNN parameters are frozen.
        # This GRU has one layer and zero dropout, so toggling execution mode
        # changes no weights or running statistics.
        self.backbone.eval()
        self.backbone.temporal.train(mode)
        return self

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu()
            for name, value in self.state_dict().items()
            if not name.startswith("backbone.")
        }

    def load_adapter_state_dict(
        self, state_dict: dict[str, torch.Tensor], strict: bool = True
    ):
        expected = {
            name for name in self.state_dict() if not name.startswith("backbone.")
        }
        supplied = set(state_dict)
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"EI adapter mismatch; missing={missing}, unexpected={unexpected}"
            )
        own = self.state_dict()
        own.update(state_dict)
        return self.load_state_dict(own, strict=True)

    @staticmethod
    def file_sha256(path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def forward_libero(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.backbone(batch)

    def _encode_views(
        self,
        context_rgb: torch.Tensor,
        context_wrist: torch.Tensor,
        context_side: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            context_rgb.shape == context_wrist.shape == context_side.shape
            and context_rgb.ndim == 5
        ):
            raise ValueError("ARX5 requires three matching BxTxCxHxW views")
        batch, time = context_rgb.shape[:2]
        features = []
        for view in (context_rgb, context_wrist, context_side):
            feature = self.backbone.visual(view.reshape(batch * time, *view.shape[2:]))
            features.append(feature)
        concatenated = torch.cat(features, dim=-1)
        mean_feature = torch.stack(features, dim=0).mean(dim=0)
        fused = self.arx5_view_norm(
            mean_feature + self.arx5_view_adapter(concatenated)
        ).reshape(batch, time, self.hidden)
        _, recurrent = self.backbone.temporal(fused)
        return recurrent[-1]

    def _encode_cached_views(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[2:] != (3, self.hidden):
            raise ValueError("cached ARX5 views must have shape BxTx3xH")
        batch, time = features.shape[:2]
        flattened = features.reshape(batch * time, 3, self.hidden)
        concatenated = flattened.reshape(batch * time, self.hidden * 3)
        mean_feature = flattened.mean(dim=1)
        fused = self.arx5_view_norm(
            mean_feature + self.arx5_view_adapter(concatenated)
        ).reshape(batch, time, self.hidden)
        _, recurrent = self.backbone.temporal(fused)
        return recurrent[-1]

    def encode_arx5_context(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        visual = (
            self._encode_cached_views(batch["context_visual"])
            if "context_visual" in batch
            else self._encode_views(
                batch["context_rgb"], batch["context_wrist"], batch["context_side"]
            )
        )
        state = batch["robot_state"]
        expected = (
            visual.shape[0],
            self.backbone.context_frames,
            self.arx5_state_dim,
        )
        if state.shape != expected:
            raise ValueError(f"ARX5 state shape {tuple(state.shape)} != {expected}")
        state_feature = self.arx5_state_adapter(state.flatten(1))
        task_index = batch["task_index"].long().reshape(-1)
        if task_index.shape[0] != visual.shape[0]:
            raise ValueError("task index batch mismatch")
        task_feature = self.arx5_task_embedding(task_index)
        joined = torch.cat((visual, state_feature, task_feature), dim=-1)
        context = (visual + state_feature + task_feature) / 3.0
        return self.arx5_context_norm(
            context + self.arx5_context_adapter(joined)
        )

    def predict_arx5_world(
        self, context: torch.Tensor, latent_actions: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if latent_actions.shape[1:] != (self.horizon, self.latent_action_dim):
            raise ValueError("latent action shape mismatch")
        value = (
            context[:, None]
            + self.arx5_latent_action_projection(latent_actions)
            + self.backbone.step_embedding[None]
        )
        value, routes, balance, route_logits = self.backbone.dynamics(value)
        value = value + self.arx5_world_adapter(value)
        return {
            "future_latent": value,
            "phase_logits": self.arx5_phase_head(value),
            "gripper_prediction": self.arx5_gripper_head(value).squeeze(-1),
            "routes": routes,
            "route_logits": route_logits,
            "route_balance": balance,
        }

    def encode_future_arx5(self, future_rgb: torch.Tensor) -> torch.Tensor:
        batch, time = future_rgb.shape[:2]
        if time != self.horizon:
            raise ValueError("future RGB horizon mismatch")
        with torch.no_grad():
            return self.backbone.visual(
                future_rgb.reshape(batch * time, *future_rgb.shape[2:])
            ).reshape(batch, time, self.hidden)

    def arx5_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        context = self.encode_arx5_context(batch)
        native_actions = batch["future_actions"]
        if native_actions.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("ARX5 action shape mismatch")
        latent_actions = self.arx5_action_codec.encode(native_actions)
        flow = self.arx5_action_flow.training_loss(context, latent_actions)
        anchor_latent = self.arx5_action_anchor(context).reshape_as(latent_actions)
        anchor = F.smooth_l1_loss(anchor_latent, latent_actions)
        first_step = F.smooth_l1_loss(
            anchor_latent[:, 0], latent_actions[:, 0]
        )
        decoded_anchor = self.arx5_action_codec.decode(anchor_latent)
        native_first_step = F.smooth_l1_loss(
            decoded_anchor[:, 0], native_actions[:, 0]
        )
        first_gripper = F.smooth_l1_loss(
            decoded_anchor[:, 0, 6], native_actions[:, 0, 6]
        )
        reconstruction = self.arx5_action_codec.reconstruction_loss(native_actions)
        world = self.predict_arx5_world(context, latent_actions)
        target_latent = (
            batch["future_visual"].detach()
            if "future_visual" in batch
            else self.encode_future_arx5(batch["future_rgb"])
        )
        latent_regression = F.smooth_l1_loss(world["future_latent"], target_latent)
        latent_cosine = 1.0 - F.cosine_similarity(
            world["future_latent"], target_latent, dim=-1
        ).mean()
        phase = F.cross_entropy(
            world["phase_logits"].reshape(-1, self.phase_classes),
            batch["phase_labels"].reshape(-1),
        )
        gripper = F.smooth_l1_loss(
            world["gripper_prediction"], native_actions[..., 6]
        )
        total = (
            self.arx5_flow_loss_weight * flow
            + self.arx5_anchor_loss_weight * anchor
            + self.arx5_first_step_loss_weight * first_step
            + self.arx5_native_first_step_loss_weight * native_first_step
            + self.arx5_first_gripper_loss_weight * first_gripper
            + 0.20 * reconstruction
            + 0.40 * latent_regression
            + 0.20 * latent_cosine
            + 0.10 * phase
            + 0.10 * gripper
        )
        return {
            "total": total,
            "flow": flow,
            "anchor": anchor,
            "first_step": first_step,
            "native_first_step": native_first_step,
            "first_gripper": first_gripper,
            "reconstruction": reconstruction,
            "world_latent": latent_regression,
            "world_cosine": latent_cosine,
            "phase": phase,
            "gripper": gripper,
            "context": context,
        }

    @torch.no_grad()
    def sample_arx5_actions(
        self,
        batch: dict[str, torch.Tensor],
        steps: int = 12,
        anchor_weight: float = 0.5,
    ) -> torch.Tensor:
        if not 0.0 <= anchor_weight <= 1.0:
            raise ValueError("anchor weight must be in [0, 1]")
        context = self.encode_arx5_context(batch)
        anchor = self.arx5_action_anchor(context).reshape(
            context.shape[0], self.horizon, self.latent_action_dim
        )
        if anchor_weight == 1.0:
            return self.arx5_action_codec.decode(anchor)
        sampled = self.arx5_action_flow.sample(context, steps=steps)
        if anchor_weight == 0.0:
            return self.arx5_action_codec.decode(sampled)
        latent = sampled * (1.0 - anchor_weight) + anchor * anchor_weight
        return self.arx5_action_codec.decode(latent)

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        backbone = sum(parameter.numel() for parameter in self.backbone.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {"total": total, "backbone": backbone, "trainable_arx5": trainable}
