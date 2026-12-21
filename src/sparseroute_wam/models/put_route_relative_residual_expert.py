"""Tiny route-relative sparse residual expert for RLBench PutUmbrella."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


SCHEMA = "sparseroute-wam.rlbench-put-route-relative-residual.v1"
TASK = "put_umbrella_in_umbrella_stand"
EPISODE_RE = re.compile(r"episode(\d+)\.npz$")


class SparseRouteRelativeResidual(nn.Module):
    def __init__(self, visual_dim: int, width: int = 64, experts: int = 4, top_k: int = 2):
        super().__init__()
        if not 1 <= top_k <= experts:
            raise ValueError("top_k must be within expert count")
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.visual = nn.Sequential(
            nn.Linear(int(visual_dim), int(width)), nn.LayerNorm(int(width)), nn.SiLU()
        )
        self.action = nn.Sequential(
            nn.Linear(7, int(width)), nn.LayerNorm(int(width)), nn.SiLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(int(width) * 2, int(width)), nn.LayerNorm(int(width)), nn.SiLU()
        )
        self.router = nn.Linear(int(width), int(experts))
        self.expert_w1 = nn.Parameter(torch.empty(int(experts), int(width), int(width)))
        self.expert_b1 = nn.Parameter(torch.zeros(int(experts), int(width)))
        self.expert_w2 = nn.Parameter(torch.empty(int(experts), int(width), int(width)))
        self.expert_b2 = nn.Parameter(torch.zeros(int(experts), int(width)))
        nn.init.xavier_uniform_(self.expert_w1)
        nn.init.xavier_uniform_(self.expert_w2)
        self.residual = nn.Linear(int(width), 7)

    def forward(self, visual: torch.Tensor, action: torch.Tensor):
        value = self.fusion(torch.cat((self.visual(visual), self.action(action)), dim=-1))
        logits = self.router(value)
        top_values, top_indices = logits.topk(self.top_k, dim=-1)
        weights = top_values.softmax(dim=-1)
        hidden = F.silu(
            torch.einsum("bi,eoi->beo", value, self.expert_w1) + self.expert_b1[None]
        )
        outputs = torch.einsum("bei,eoi->beo", hidden, self.expert_w2) + self.expert_b2[None]
        selected = outputs.gather(
            1, top_indices[..., None].expand(-1, -1, value.shape[-1])
        )
        routed = value + (selected * weights[..., None]).sum(dim=1)
        probabilities = logits.softmax(dim=-1)
        balance = (probabilities.mean(dim=0) ** 2).sum()
        return self.residual(routed), top_indices, balance


class PutRouteRelativeResidualRuntime:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        payload = torch.load(Path(checkpoint_path), map_location="cpu")
        if payload.get("schema") != SCHEMA or payload.get("task") != TASK:
            raise ValueError("unsupported Put route-relative residual checkpoint")
        for key in ("official_validation_used", "sealed_test_used", "simulator_privileged_state_used"):
            if payload.get(key) is not False:
                raise ValueError(f"unsafe Put route-relative checkpoint: {key}")
        config = payload["config"]
        self.model = SparseRouteRelativeResidual(
            int(config["visual_dim"]), int(config["width"]),
            int(config["experts"]), int(config["top_k"]),
        ).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        norm = payload["normalization"]
        self.visual_mean = norm["visual_mean"].float().to(device)
        self.visual_scale = norm["visual_scale"].float().to(device)
        self.action_mean = norm["candidate_action_mean"].float().to(device)
        self.action_scale = norm["candidate_action_scale"].float().to(device)
        self.residual_scale = norm["residual_scale"].float().to(device)
        self.feature_cache_root = Path(payload["feature_cache_root"])
        self.device = device
        self.parameter_count = int(payload["parameter_count"])
        self._reference_cache: dict[int, np.ndarray] = {}

    def reference_feature(self, selected_path: Path, index: int) -> np.ndarray:
        match = EPISODE_RE.search(Path(selected_path).name)
        if match is None:
            raise ValueError(f"cannot identify route episode from {selected_path}")
        episode = int(match.group(1))
        if episode > 63:
            raise ValueError("route-relative reference must be train-only")
        if episode not in self._reference_cache:
            path = (
                self.feature_cache_root / TASK / "variation_0"
                / f"episode_{episode:03d}.npy"
            )
            self._reference_cache[episode] = np.asarray(np.load(path), np.float32)
        values = self._reference_cache[episode]
        return values[min(max(int(index), 0), len(values) - 1)]

    @torch.inference_mode()
    def predict(
        self,
        current_features: np.ndarray,
        reference_features: np.ndarray,
        candidate_normalized_action: np.ndarray,
    ) -> dict[str, Any]:
        current = np.asarray(current_features, np.float32)
        reference = np.asarray(reference_features, np.float32)
        visual_input = np.concatenate(
            (current.reshape(-1), reference.reshape(-1), (current - reference).reshape(-1))
        ).astype(np.float32)
        visual = torch.as_tensor(visual_input[None], device=self.device)
        candidate = torch.as_tensor(
            np.asarray(candidate_normalized_action, np.float32).reshape(1, 7),
            device=self.device,
        )
        visual_z = (visual - self.visual_mean) / self.visual_scale
        action_z = (candidate - self.action_mean) / self.action_scale
        residual_z, routes, _ = self.model(visual_z, action_z)
        residual = residual_z * self.residual_scale
        corrected = candidate + residual
        return {
            "corrected_normalized_action": corrected[0].float().cpu().numpy(),
            "residual_normalized_action": residual[0].float().cpu().numpy(),
            "routes": routes[0].cpu().tolist(),
            "visual_mean_abs_z": float(visual_z.abs().mean().item()),
            "visual_max_abs_z": float(visual_z.abs().max().item()),
        }
