#!/usr/bin/env python3
"""Train a tiny task-isolated RGB-D grasp adapter for PutUmbrella.

The adapter sees only the initial front RGB-D observation.  Episodes 0--63
optimize its weights and episodes 64--71 select the random seed; later splits
are never loaded.  It predicts the absolute gripper-centre keypoint used to
align an otherwise frozen train-only trajectory route.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
)


EPISODE_RE = re.compile(r"episode(\d+)\.npz$")


class VisualGraspAdapter(nn.Module):
    """Pixel-supervised RGB-D attention plus a bounded tool-centre residual."""

    def __init__(self, target_mean: torch.Tensor, target_scale: torch.Tensor):
        super().__init__()
        self.register_buffer("target_mean", target_mean.reshape(1, 3))
        self.register_buffer("target_scale", target_scale.reshape(1, 3))
        self.encoder = nn.Sequential(
            nn.Conv2d(9, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=4, dilation=4), nn.SiLU(),
        )
        self.heatmap = nn.Conv2d(64, 1, 1)
        self.residual = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3), nn.Tanh(),
        )
        self.register_buffer(
            "residual_limit", torch.tensor([0.05, 0.05, 0.035]).reshape(1, 3)
        )

    def forward(
        self, observation: torch.Tensor, *, return_logits: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        feature = self.encoder(observation)
        logits = self.heatmap(feature).flatten(1)
        finite = observation[:, 8].flatten(1) > 0.5
        world_z = observation[:, 5].flatten(1) * 0.5 + 1.0
        valid = finite & (world_z >= 0.90) & (world_z <= 1.08)
        logits = logits.masked_fill(~valid, -1e4)
        attention = torch.softmax(logits, dim=-1)
        world = torch.stack(
            (
                observation[:, 3].flatten(1) * 0.5,
                observation[:, 4].flatten(1) * 0.5,
                world_z,
            ),
            dim=-1,
        )
        surface = torch.einsum("bn,bnd->bd", attention, world)
        pooled = torch.einsum(
            "bn,bcn->bc", attention, feature.flatten(2)
        )
        predicted = surface + self.residual(pooled) * self.residual_limit
        return (predicted, logits) if return_logits else predicted


def observation_tensor(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    rgbf = np.asarray(rgb, np.float32) / 255.0
    points = np.asarray(points, np.float32)
    finite = np.all(np.isfinite(points), axis=-1, keepdims=True)
    clean = np.where(finite, points, 0.0)
    normalized_points = np.empty_like(clean)
    normalized_points[..., 0:2] = clean[..., 0:2] / 0.5
    normalized_points[..., 2] = (clean[..., 2] - 1.0) / 0.5
    height, width = rgbf.shape[:2]
    y, x = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    channels = np.concatenate(
        (rgbf, normalized_points, x[..., None], y[..., None], finite.astype(np.float32)),
        axis=-1,
    )
    return channels.transpose(2, 0, 1).astype(np.float32)


def load_examples(
    root: Path,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, int]], list[str]]:
    examples: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    sources = []
    for path in root.glob("**/put_umbrella_in_umbrella_stand/**/episode*.npz"):
        match = EPISODE_RE.search(path.name)
        if match is None:
            continue
        index = int(match.group(1))
        if index > 71:
            continue
        with np.load(path) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            close = np.flatnonzero(gripper < 0.5)
            if not close.size:
                continue
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            observation = observation_tensor(episode["front_rgb"][0], points)
            target = np.asarray(
                episode["ee_pose"][int(close[0]), :3], np.float32
            )
            distance = np.linalg.norm(points - target, axis=-1)
            valid = (
                np.all(np.isfinite(points), axis=-1)
                & (points[..., 2] >= 0.90)
                & (points[..., 2] <= 1.08)
            )
            distance[~valid] = np.inf
            target_pixel = int(np.argmin(distance))
        examples[index] = (observation, target, target_pixel)
        sources.append(str(path))
    required = set(range(72))
    missing = sorted(required - set(examples))
    if missing:
        raise RuntimeError(f"missing train/selection episodes: {missing}")
    return examples, sources


def augment(batch: torch.Tensor) -> torch.Tensor:
    output = batch.clone()
    brightness = torch.empty(len(output), 1, 1, 1, device=output.device).uniform_(0.85, 1.15)
    output[:, :3] = (output[:, :3] * brightness).clamp(0.0, 1.0)
    output[:, :3] = (output[:, :3] + 0.015 * torch.randn_like(output[:, :3])).clamp(0.0, 1.0)
    return output


@torch.no_grad()
def evaluate(model: nn.Module, observations: torch.Tensor, targets: torch.Tensor) -> dict:
    model.eval()
    predicted = model(observations)
    xyz = torch.linalg.vector_norm(predicted - targets, dim=-1)
    xy = torch.linalg.vector_norm(predicted[:, :2] - targets[:, :2], dim=-1)
    return {
        "mean_xy_m": float(xy.mean()),
        "median_xy_m": float(xy.median()),
        "p90_xy_m": float(torch.quantile(xy, 0.9)),
        "mean_xyz_m": float(xyz.mean()),
        "within_10mm": float((xy <= 0.010).float().mean()),
        "within_20mm": float((xy <= 0.020).float().mean()),
        "per_episode_xy_m": [float(value) for value in xy],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260920, 20260921, 20260922])
    args = parser.parse_args()
    examples, sources = load_examples(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_indices = list(range(64))
    selection_indices = list(range(64, 72))
    train_x = torch.from_numpy(np.stack([examples[i][0] for i in train_indices])).to(device)
    train_y = torch.from_numpy(np.stack([examples[i][1] for i in train_indices])).to(device)
    train_pixel = torch.tensor([examples[i][2] for i in train_indices], device=device)
    selection_x = torch.from_numpy(np.stack([examples[i][0] for i in selection_indices])).to(device)
    selection_y = torch.from_numpy(np.stack([examples[i][1] for i in selection_indices])).to(device)
    target_mean = train_y.mean(0)
    target_scale = train_y.std(0).clamp_min(0.02)
    summaries = []
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = VisualGraspAdapter(target_mean, target_scale).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator(device=device).manual_seed(seed)
        for step in range(1, args.steps + 1):
            indices = torch.randint(0, len(train_x), (16,), generator=generator, device=device)
            prediction, logits = model(
                augment(train_x[indices]), return_logits=True
            )
            target = train_y[indices]
            coordinate_loss = F.smooth_l1_loss(
                (prediction - target) / target_scale,
                torch.zeros_like(prediction), beta=0.25,
            )
            pixel_loss = F.cross_entropy(logits, train_pixel[indices])
            loss = coordinate_loss + 0.20 * pixel_loss
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        train_metrics = evaluate(model, train_x, train_y)
        selection_metrics = evaluate(model, selection_x, selection_y)
        payload = {
            "schema": "sparseroute-wam.rlbench-put-visual-grasp-adapter.v1",
            "protocol": {
                "optimization_episode_indices": [0, 63],
                "selection_episode_indices": [64, 71],
                "official_validation_used": False,
                "sealed_test_used": False,
            },
            "config": {
                "input_channels": 9,
                "image_size": 64,
                "architecture": "pixel_attention_bounded_residual",
            },
            "seed": seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "train_metrics": train_metrics,
            "selection_metrics": selection_metrics,
            "source_count": len(sources),
        }
        checkpoint = args.output_dir / f"seed_{seed}.pt"
        torch.save(payload, checkpoint)
        summaries.append({"seed": seed, "checkpoint": str(checkpoint), **selection_metrics})
        print(json.dumps(summaries[-1]), flush=True)
    selected = min(summaries, key=lambda row: (row["mean_xy_m"], row["p90_xy_m"]))
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "sparseroute-wam.rlbench-phase530-put-visual-grasp-attention.v1",
        "selected": selected,
        "seeds": summaries,
        "official_validation_used": False,
        "sealed_test_used": False,
    }, indent=2) + "\n")
    print(json.dumps({"selected": selected}, indent=2), flush=True)


if __name__ == "__main__":
    main()
