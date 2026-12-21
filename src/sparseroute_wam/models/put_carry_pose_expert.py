"""Tiny sparse SE(3) endpoint expert for RLBench PutUmbrella carry states."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


SCHEMA = "sparseroute-wam.rlbench-put-carry-pose.v2"
TASK = "put_umbrella_in_umbrella_stand"


class SparsePutCarryPose(nn.Module):
    """Top-k sparse adapter predicting XYZ and rotation-vector endpoint deltas."""

    def __init__(
        self, visual_dim: int, width: int = 64, experts: int = 4, top_k: int = 2
    ) -> None:
        super().__init__()
        if not 1 <= int(top_k) <= int(experts):
            raise ValueError("top_k must be within expert count")
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.visual = nn.Sequential(
            nn.Linear(int(visual_dim), int(width)),
            nn.LayerNorm(int(width)),
            nn.SiLU(),
        )
        self.phase = nn.Sequential(
            nn.Linear(1, int(width)), nn.LayerNorm(int(width)), nn.SiLU()
        )
        self.state = nn.Sequential(
            nn.Linear(7, int(width)), nn.LayerNorm(int(width)), nn.SiLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(int(width) * 3, int(width)),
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
        self.pose_delta = nn.Linear(int(width), 6)

    def forward(
        self, visual: torch.Tensor, phase: torch.Tensor, state: torch.Tensor
    ):
        value = self.fusion(
            torch.cat((self.visual(visual), self.phase(phase), self.state(state)), -1)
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
        routed = value + (selected * weights[..., None]).sum(1)
        probabilities = logits.softmax(-1)
        balance = (probabilities.mean(0) ** 2).sum()
        return self.pose_delta(routed), top_indices, balance


class PutCarryPoseRuntime:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint_path), map_location="cpu")
        if payload.get("schema") != SCHEMA or payload.get("task") != TASK:
            raise ValueError("unsupported Put carry-pose checkpoint")
        for key in (
            "official_validation_used",
            "sealed_test_used",
            "simulator_privileged_state_used",
        ):
            if payload.get(key) is not False:
                raise ValueError(f"unsafe Put carry-pose checkpoint: {key}")
        config = payload["config"]
        self.model = SparsePutCarryPose(
            int(config["visual_dim"]),
            int(config["width"]),
            int(config["experts"]),
            int(config["top_k"]),
        ).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        norm = payload["normalization"]
        self.visual_mean = norm["visual_mean"].float().to(device)
        self.visual_scale = norm["visual_scale"].float().to(device)
        self.phase_mean = norm["phase_mean"].float().to(device)
        self.phase_scale = norm["phase_scale"].float().to(device)
        self.state_mean = norm["state_mean"].float().to(device)
        self.state_scale = norm["state_scale"].float().to(device)
        self.target_mean = norm["target_mean"].float().to(device)
        self.target_scale = norm["target_scale"].float().to(device)
        self.device = device
        self.parameter_count = int(payload["parameter_count"])

    @torch.inference_mode()
    def predict(
        self, features: np.ndarray, remaining_fraction: float, ee_pose: np.ndarray
    ) -> dict[str, Any]:
        visual = torch.as_tensor(
            np.asarray(features, np.float32).reshape(1, -1), device=self.device
        )
        phase = torch.as_tensor(
            [[float(remaining_fraction)]], dtype=torch.float32, device=self.device
        )
        state_np = np.asarray(ee_pose, np.float32).reshape(7).copy()
        state_np[3:7] /= max(float(np.linalg.norm(state_np[3:7])), 1e-8)
        if state_np[6] < 0.0:
            state_np[3:7] *= -1.0
        state = torch.as_tensor(state_np[None], device=self.device)
        visual_z = (visual - self.visual_mean) / self.visual_scale
        phase_z = (phase - self.phase_mean) / self.phase_scale
        state_z = (state - self.state_mean) / self.state_scale
        target_z, routes, _ = self.model(visual_z, phase_z, state_z)
        target = target_z * self.target_scale + self.target_mean
        pose = target[0].float().cpu().numpy()
        return {
            "endpoint_delta": pose[:3],
            "orientation_delta_rotvec": pose[3:6],
            "routes": routes[0].cpu().tolist(),
            "visual_mean_abs_z": float(visual_z.abs().mean()),
            "visual_max_abs_z": float(visual_z.abs().max()),
        }
