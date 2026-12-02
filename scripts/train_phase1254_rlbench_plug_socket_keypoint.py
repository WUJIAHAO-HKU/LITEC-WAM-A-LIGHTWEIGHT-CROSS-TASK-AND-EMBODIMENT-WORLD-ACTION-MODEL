#!/usr/bin/env python3
"""Train a tiny RGB-D Plug socket keypoint head from train-only simulation.

Optimization resets 0--63 provide the socket-hole pixel and insertion waypoint
as training supervision.  The deployable head consumes only front RGB-D;
selection, gate, official-validation, and sealed-test data are never loaded.
Four deterministic folds estimate pixel and endpoint accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "src"))

from sparseroute_wam.models.rlbench_trajectory_route import (  # noqa: E402
    pointcloud_from_depth_and_camera_params,
)


class TinyKeypointUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=1), nn.SiLU())
        self.enc2 = nn.Sequential(nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(40, 40, 3, padding=1), nn.SiLU())
        self.enc3 = nn.Sequential(nn.Conv2d(40, 64, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU())
        self.dec2 = nn.Sequential(nn.Conv2d(104, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 40, 3, padding=1), nn.SiLU())
        self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 24, 3, padding=1), nn.SiLU())
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.enc1(x)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.dec2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        e = self.dec1(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        return self.head(e).flatten(1)


def project(xyz: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    rotation_inverse = np.asarray(extrinsics[:3, :3], np.float64).T
    projection = np.asarray(intrinsics, np.float64) @ np.concatenate(
        (rotation_inverse, -rotation_inverse @ extrinsics[:3, 3, None]), axis=1
    )
    pixel = projection @ np.concatenate((xyz, np.ones(1)))
    return (pixel[:2] / pixel[2]).astype(np.float32)


def load_train() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = Path(
        "/root/blockdata1/eiwam_rlbench_results/phase1253_rlbench_plug_train_geometry"
    )
    inputs, points, targets_uv, targets_xyz = [], [], [], []
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coords = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(np.float32)
    for episode_index in range(64):
        with np.load(root / f"episode{episode_index}.npz", allow_pickle=False) as episode:
            if str(episode["schema"]) != "eiwam.rlbench-plug-train-geometry.v1":
                raise ValueError(f"unexpected geometry schema in episode{episode_index}")
            if bool(episode["policy_privileged_state_used"]):
                raise ValueError("collector reports privileged policy input")
            xyz = np.asarray(episode["insertion_waypoint_pose"][:3], np.float32)
            socket_center = np.asarray(episode["socket_hole_center"], np.float32)
            extrinsics = np.asarray(episode["front_extrinsics"], np.float32)
            intrinsics = np.asarray(episode["front_intrinsics"], np.float32)
            cloud = np.asarray(episode["front_point_cloud"], np.float32)
            rgb = np.asarray(episode["front_rgb"], np.float32) / 255.0
        normalized_xyz = (cloud - np.asarray([0.32, 0.0, 0.90], np.float32)) / np.asarray([0.30, 0.30, 0.20], np.float32)
        value = np.concatenate((rgb.transpose(2, 0, 1), normalized_xyz.transpose(2, 0, 1), coords), 0)
        inputs.append(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))
        points.append(cloud)
        targets_uv.append(project(socket_center, extrinsics, intrinsics))
        targets_xyz.append(xyz)
    return np.stack(inputs), np.stack(points), np.stack(targets_uv), np.stack(targets_xyz)


def expected_uv(logits: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits, dim=1).reshape(-1, 64, 64)
    axis = torch.arange(64, device=logits.device, dtype=logits.dtype)
    u = (probability.sum(1) * axis[None]).sum(1)
    v = (probability.sum(2) * axis[None]).sum(1)
    return torch.stack((u, v), 1)


def target_distribution(uv: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    axis = torch.arange(64, device=uv.device, dtype=uv.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    squared = (xx[None] - uv[:, 0, None, None]).square() + (yy[None] - uv[:, 1, None, None]).square()
    value = torch.exp(-0.5 * squared / (sigma * sigma)).flatten(1)
    return value / value.sum(1, keepdim=True).clamp_min(1e-8)


def geometry_feature(cloud: np.ndarray, uv: np.ndarray) -> np.ndarray:
    u, v = np.rint(uv).astype(int)
    u, v = int(np.clip(u, 2, 61)), int(np.clip(v, 2, 61))
    patch = cloud[v - 2:v + 3, u - 2:u + 3].reshape(-1, 3)
    patch = patch[np.all(np.isfinite(patch), axis=1)]
    surface = np.median(patch, axis=0)
    centered = patch - patch.mean(0, keepdims=True)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    normal = axes[-1]
    # The fixed front camera lies near (1.5, 0, 1.5); orient the normal toward it.
    camera_hint = np.asarray([1.5, 0.0, 1.5], np.float32)
    if float(normal @ (camera_hint - surface)) < 0.0:
        normal = -normal
    return np.concatenate((surface, normal, uv / 64.0)).astype(np.float64)


def fit_geometry(features: np.ndarray, xyz: np.ndarray, alpha: float = 0.1) -> dict[str, np.ndarray]:
    mean = features.mean(0); scale = np.maximum(features.std(0), 1e-5)
    design = (features - mean) / scale; target_mean = xyz.mean(0)
    weights = np.linalg.solve(design.T @ design + alpha * np.eye(design.shape[1]), design.T @ (xyz - target_mean))
    return {"mean": mean, "scale": scale, "target_mean": target_mean, "weights": weights}


def apply_geometry(model: dict[str, np.ndarray], feature: np.ndarray) -> np.ndarray:
    return model["target_mean"] + ((feature - model["mean"]) / model["scale"]) @ model["weights"]


def train_fold(x: torch.Tensor, uv: torch.Tensor, train_ids: np.ndarray, val_ids: np.ndarray, steps: int, seed: int) -> tuple[TinyKeypointUNet, dict]:
    torch.manual_seed(seed); model = TinyKeypointUNet().cuda(); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    model.train()
    for _ in range(steps):
        selected = train_ids[torch.randint(len(train_ids), (16,), generator=generator, device="cuda").cpu().numpy()]
        batch = x[selected].cuda(non_blocking=True); target_uv = uv[selected].cuda(non_blocking=True)
        shift = torch.randint(-4, 5, (len(selected), 2), generator=generator, device="cuda").to(batch.dtype)
        theta = torch.eye(2, 3, device="cuda", dtype=batch.dtype)[None].repeat(len(selected), 1, 1)
        theta[:, 0, 2] = -2.0 * shift[:, 0] / 63.0; theta[:, 1, 2] = -2.0 * shift[:, 1] / 63.0
        grid = F.affine_grid(theta, batch.shape, align_corners=True)
        batch = F.grid_sample(batch, grid, align_corners=True, padding_mode="zeros")
        batch[:, :3] = (batch[:, :3] * (0.9 + 0.2 * torch.rand((len(selected), 1, 1, 1), generator=generator, device="cuda"))).clamp(0, 1)
        target_uv = (target_uv + shift).clamp(0, 63)
        logits = model(batch); distribution = target_distribution(target_uv)
        localization = ((expected_uv(logits) - target_uv) / 64.0).square().mean()
        loss = -(distribution * torch.log_softmax(logits, 1)).sum(1).mean() + 10.0 * localization
        optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
    model.eval()
    with torch.no_grad(): prediction = expected_uv(model(x[val_ids].cuda())).cpu().numpy()
    error = np.linalg.norm(prediction - uv[val_ids].numpy(), axis=1)
    return model, {"uv_mean_px": float(error.mean()), "uv_median_px": float(np.median(error)), "prediction": prediction}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True); parser.add_argument("--steps", type=int, default=800); args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    inputs, clouds, target_uv, target_xyz = load_train(); x = torch.from_numpy(inputs); uv = torch.from_numpy(target_uv)
    folds = []; endpoint_errors = []; chosen_steps = int(args.steps)
    for fold in range(4):
        val_ids = np.flatnonzero(np.arange(64) % 4 == fold); train_ids = np.flatnonzero(np.arange(64) % 4 != fold)
        model, metrics = train_fold(x, uv, train_ids, val_ids, chosen_steps, 20260911 + fold)
        train_geometry = np.stack([geometry_feature(clouds[i], target_uv[i]) for i in train_ids])
        geometry = fit_geometry(train_geometry, target_xyz[train_ids])
        predicted_xyz = np.stack([apply_geometry(geometry, geometry_feature(clouds[i], p)) for i, p in zip(val_ids, metrics.pop("prediction"))])
        error = np.linalg.norm(predicted_xyz - target_xyz[val_ids], axis=1)
        endpoint_errors.extend(error.tolist()); metrics.update({"fold": fold, "endpoint_mean_mm": float(error.mean() * 1000), "endpoint_median_mm": float(np.median(error) * 1000)}); folds.append(metrics); print(json.dumps(metrics), flush=True)
    final_model, _ = train_fold(x, uv, np.arange(64), np.arange(64), chosen_steps, 20260919)
    all_geometry = np.stack([geometry_feature(clouds[i], target_uv[i]) for i in range(64)]); geometry = fit_geometry(all_geometry, target_xyz)
    checkpoint = {"schema": "sparseroute-wam.rlbench-plug-front-keypoint.v1", "state_dict": final_model.state_dict(), "geometry": {k: torch.from_numpy(v.astype(np.float32)) for k, v in geometry.items()}, "input_normalization": {"xyz_center": [0.32, 0.0, 0.90], "xyz_scale": [0.30, 0.30, 0.20]}, "training_supervision": ["socket_hole_center", "insertion_waypoint_pose"], "inference_inputs": ["front_rgb", "front_point_cloud"], "policy_privileged_state_used": False, "optimization_episode_indices": [0, 63], "official_validation_used": False, "sealed_test_used": False, "parameter_count": sum(p.numel() for p in final_model.parameters())}
    torch.save(checkpoint, args.out / "plug_front_keypoint.pt")
    endpoint_errors = np.asarray(endpoint_errors)
    summary = {"schema": "sparseroute-wam.rlbench-plug-socket-keypoint-cv.v1", "folds": folds, "endpoint_mean_mm": float(endpoint_errors.mean() * 1000), "endpoint_median_mm": float(np.median(endpoint_errors) * 1000), "endpoint_p90_mm": float(np.percentile(endpoint_errors, 90) * 1000), "parameter_count": checkpoint["parameter_count"], "training_supervision": ["socket_hole_center", "insertion_waypoint_pose"], "inference_inputs": ["front_rgb", "front_point_cloud"], "policy_privileged_state_used": False, "optimization_episode_indices": [0, 63], "official_validation_used": False, "sealed_test_used": False}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n"); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
