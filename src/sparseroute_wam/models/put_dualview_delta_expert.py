"""Tiny action-conditioned dual-view dynamics expert for RLBench PutUmbrella.

The module deliberately contains no simulator access.  It consumes frozen visual
features and a candidate route action chunk, then predicts the future latent
delta and two observable demonstration events (phase and imminent release).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


CHECKPOINT_SCHEMAS = {
    "sparseroute-wam.rlbench-put-dualview-delta-expert.v1",
    "sparseroute-wam.rlbench-put-dualview-delta-expert.v2",
    "sparseroute-wam.rlbench-dualview-delta-expert.v1",
    "sparseroute-wam.rlbench-dualview-delta-expert.v2",
}
PUT_TASK = "put_umbrella_in_umbrella_stand"


class SparseDualViewDeltaExpert(nn.Module):
    """Four tiny conditional experts with top-k routing."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        target_dim: int,
        width: int = 64,
        experts: int = 4,
        top_k: int = 2,
        action_proposal_dim: int = 0,
    ) -> None:
        super().__init__()
        if not 1 <= int(top_k) <= int(experts):
            raise ValueError("top_k must be within expert count")
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.visual = nn.Sequential(
            nn.Linear(int(input_dim), int(width)),
            nn.LayerNorm(int(width)),
            nn.SiLU(),
        )
        self.action = nn.Sequential(
            nn.Linear(int(action_dim), int(width)),
            nn.LayerNorm(int(width)),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(int(width) * 2, int(width)),
            nn.LayerNorm(int(width)),
            nn.SiLU(),
        )
        self.router = nn.Linear(int(width), int(experts))
        self.expert_w1 = nn.Parameter(
            torch.empty(int(experts), int(width), int(width))
        )
        self.expert_b1 = nn.Parameter(torch.zeros(int(experts), int(width)))
        self.expert_w2 = nn.Parameter(
            torch.empty(int(experts), int(width), int(width))
        )
        self.expert_b2 = nn.Parameter(torch.zeros(int(experts), int(width)))
        nn.init.xavier_uniform_(self.expert_w1)
        nn.init.xavier_uniform_(self.expert_w2)
        self.delta = nn.Linear(int(width), int(target_dim))
        self.phase = nn.Linear(int(width), 3)
        self.release = nn.Linear(int(width), 1)
        self.action_proposal = (
            nn.Linear(int(width), int(action_proposal_dim))
            if int(action_proposal_dim) > 0
            else None
        )

    def _encode(
        self, visual: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value = self.fusion(
            torch.cat((self.visual(visual), self.action(actions)), dim=-1)
        )
        logits = self.router(value)
        top_values, top_indices = logits.topk(self.top_k, dim=-1)
        weights = top_values.softmax(dim=-1)
        hidden = F.silu(
            torch.einsum("bi,eoi->beo", value, self.expert_w1)
            + self.expert_b1[None]
        )
        outputs = (
            torch.einsum("bei,eoi->beo", hidden, self.expert_w2)
            + self.expert_b2[None]
        )
        selected = outputs.gather(
            1, top_indices[..., None].expand(-1, -1, value.shape[-1])
        )
        routed = value + (selected * weights[..., None]).sum(dim=1)
        probabilities = logits.softmax(dim=-1)
        balance = (probabilities.mean(dim=0) ** 2).sum()
        return routed, top_indices, balance

    def forward(
        self, visual: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        routed, top_indices, balance = self._encode(visual, actions)
        return (
            self.delta(routed),
            self.phase(routed),
            self.release(routed).squeeze(-1),
            top_indices,
            balance,
        )

    def propose_action(
        self, visual: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        if self.action_proposal is None:
            raise RuntimeError("checkpoint has no learned action proposal head")
        routed, _, _ = self._encode(visual, actions)
        return self.action_proposal(routed)


class PutDualViewDeltaRuntime:
    """Strict checkpoint loader and normalized inference wrapper."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device,
        expected_task: str = PUT_TASK,
    ) -> None:
        payload = torch.load(Path(checkpoint_path), map_location="cpu")
        if payload.get("schema") not in CHECKPOINT_SCHEMAS:
            raise ValueError("unsupported Put dual-view delta checkpoint")
        if payload.get("task") != expected_task:
            raise ValueError(
                "dual-view delta checkpoint task mismatch: "
                f"expected {expected_task!r}, got {payload.get('task')!r}"
            )
        for key in (
            "official_validation_used",
            "sealed_test_used",
            "simulator_privileged_state_used",
        ):
            if payload.get(key) is not False:
                raise ValueError(f"unsafe Put dual-view delta checkpoint: {key}")
        config = payload["config"]
        self.model = SparseDualViewDeltaExpert(
            int(config["input_dim"]),
            int(config["action_dim"]),
            int(config["target_dim"]),
            int(config["width"]),
            int(config["experts"]),
            int(config["top_k"]),
            int(config.get("action_proposal_dim", 0)),
        ).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        normalization = payload["normalization"]
        self.visual_mean = normalization["visual_mean"].float().to(device)
        self.visual_scale = normalization["visual_scale"].float().to(device)
        self.action_mean = normalization["action_mean"].float().to(device)
        self.action_scale = normalization["action_scale"].float().to(device)
        self.target_scale = normalization["target_scale"].float().to(device)
        self.device = device
        self.task = str(expected_task)
        self.horizon = int(config["action_dim"]) // 7
        self.frame_span = int(config["future_span_frames"])
        self.parameter_count = int(payload["parameter_count"])
        if self.visual_mean.numel() != int(config["input_dim"]):
            raise ValueError("Put visual normalization dimension mismatch")
        if self.action_mean.numel() != int(config["action_dim"]):
            raise ValueError("Put action normalization dimension mismatch")

    @torch.inference_mode()
    def predict(
        self, visual_input: np.ndarray, normalized_action_chunk: np.ndarray
    ) -> dict[str, Any]:
        visual = torch.as_tensor(
            np.asarray(visual_input, np.float32).reshape(1, -1),
            device=self.device,
        )
        actions = torch.as_tensor(
            np.asarray(normalized_action_chunk, np.float32).reshape(1, -1),
            device=self.device,
        )
        if visual.shape[1] != self.visual_mean.numel():
            raise ValueError("Put runtime visual input dimension mismatch")
        if actions.shape[1] != self.action_mean.numel():
            raise ValueError("Put runtime action input dimension mismatch")
        visual = (visual - self.visual_mean) / self.visual_scale
        actions = (actions - self.action_mean) / self.action_scale
        visual_abs_z = visual.abs()
        action_abs_z = actions.abs()
        delta, phase_logits, release_logit, routes, _ = self.model(visual, actions)
        proposed_action = None
        if self.model.action_proposal is not None:
            standardized = self.model.propose_action(visual, actions)[0]
            proposed_action = (
                standardized * self.action_scale[: standardized.numel()]
                + self.action_mean[: standardized.numel()]
            ).float().cpu().numpy()
        delta = delta * self.target_scale
        phase_probability = phase_logits.softmax(dim=-1)[0]
        return {
            "future_delta": delta[0].float().cpu().numpy(),
            "future_delta_norm": float(torch.linalg.vector_norm(delta[0]).item()),
            "phase": int(phase_probability.argmax().item()),
            "phase_probability": phase_probability.float().cpu().numpy(),
            "release_probability": float(torch.sigmoid(release_logit[0]).item()),
            "routes": routes[0].cpu().tolist(),
            "visual_mean_abs_z": float(visual_abs_z.mean().item()),
            "visual_max_abs_z": float(visual_abs_z.max().item()),
            "visual_fraction_abs_z_gt_3": float((visual_abs_z > 3.0).float().mean().item()),
            "action_mean_abs_z": float(action_abs_z.mean().item()),
            "action_max_abs_z": float(action_abs_z.max().item()),
            "action_fraction_abs_z_gt_3": float((action_abs_z > 3.0).float().mean().item()),
            "proposed_normalized_action": proposed_action,
        }


def build_transformed_route_action_chunk(
    trajectory_route: Any,
    action_adapter: Any,
    normalizer: Any,
    start_index: int,
    *,
    horizon: int = 8,
    frame_interval: int = 2,
) -> np.ndarray:
    """Build the candidate chunk in the exact converted-demo latent contract.

    Each element is the transformed route's next-frame absolute pose encoded as
    delta xyz + relative axis-angle + next-frame discrete gripper, followed by
    the manifest's train-only action normalization.
    """
    selected = trajectory_route.selected
    if selected is None:
        raise RuntimeError("Put dynamics action chunk requires a selected route")
    length = len(selected.ee_pose)
    if length < 1:
        raise ValueError("selected Put route is empty")

    def transformed_pose(index: int) -> np.ndarray:
        index = min(max(int(index), 0), length - 1)
        pose = selected.ee_pose[index].copy()
        pose[:3] += trajectory_route._offset_for_index(index)
        pose[3:7] = trajectory_route._orientation_for_index(index)
        return pose

    latent_actions = []
    for offset in range(int(horizon)):
        current_index = min(
            max(int(start_index) + offset * int(frame_interval), 0), length - 1
        )
        next_index = min(current_index + 1, length - 1)
        current_pose = transformed_pose(current_index)
        next_pose = transformed_pose(next_index)
        absolute = np.concatenate(
            [next_pose, [float(selected.gripper[next_index])]]
        ).astype(np.float32)
        latent_actions.append(
            action_adapter.absolute_action_to_latent(absolute, current_pose)
        )
    values = np.stack(latent_actions).astype(np.float32)
    return normalizer.normalize_actions(values).reshape(-1).astype(np.float32)
