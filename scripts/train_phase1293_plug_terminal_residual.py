#!/usr/bin/env python3
"""Train-only episode-split CV for a compact Plug terminal residual expert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_plug_trainselect_v1/plug_charger_in_power_supply/variation0"
FRONT_CENTER = np.asarray([0.32, 0.0, 0.90], np.float32)
FRONT_SCALE = np.asarray([0.30, 0.30, 0.20], np.float32)
POSITION_SCALE = np.float32(0.10)


def pointcloud_from_depth(depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
    camera = np.stack((xx, yy, np.ones_like(xx)), -1) * depth[..., None]
    rotation_inverse = extrinsics[:3, :3].T
    center = extrinsics[:3, 3, None]
    projection = intrinsics @ np.concatenate((rotation_inverse, -rotation_inverse @ center), 1)
    inverse = np.linalg.inv(np.concatenate((projection, [[0, 0, 0, 1]]), 0))[:3]
    homogeneous = np.concatenate((camera, np.ones((h, w, 1))), -1)
    return (homogeneous.reshape(-1, 4) @ inverse.T).reshape(h, w, 3).astype(np.float32)


def rotation_matrix_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, np.float64) / max(float(np.linalg.norm(q)), 1e-8)
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], np.float32)


def view_tensor(rgb: np.ndarray, points: np.ndarray, pose: np.ndarray, wrist: bool) -> np.ndarray:
    colour = np.asarray(rgb, np.float32) / 255.0
    if wrist:
        rotation = rotation_matrix_xyzw(pose[3:])
        geometry = (np.asarray(points, np.float32) - pose[:3]) @ rotation
        geometry = geometry / 0.25
    else:
        geometry = (np.asarray(points, np.float32) - FRONT_CENTER) / FRONT_SCALE
    value = np.concatenate((colour, geometry), -1).transpose(2, 0, 1)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_samples():
    front, wrist, state, target, episode_ids, distance_to_release = [], [], [], [], [], []
    for episode_index in range(64):
        with np.load(DATA / f"episode{episode_index}.npz", allow_pickle=False) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            close = np.flatnonzero(np.diff(gripper) < -0.5) + 1
            release = np.flatnonzero(np.diff(gripper) > 0.5) + 1
            if len(close) != 1 or len(release) != 1:
                raise ValueError(f"episode{episode_index}: unexpected gripper transitions")
            release_index = int(release[0])
            final_xyz = np.asarray(episode["ee_pose"][release_index, :3], np.float32)
            start = max(int(close[0]) + 12, release_index - 64)
            frames = list(range(start, release_index, 4))
            if frames[-1] != release_index - 1:
                frames.append(release_index - 1)
            for frame in frames:
                pose = np.asarray(episode["ee_pose"][frame], np.float32)
                front_points = pointcloud_from_depth(
                    np.asarray(episode["front_depth"][frame], np.float32),
                    np.asarray(episode["front_extrinsics"][frame], np.float32),
                    np.asarray(episode["front_intrinsics"][frame], np.float32),
                )
                wrist_points = pointcloud_from_depth(
                    np.asarray(episode["wrist_depth"][frame], np.float32),
                    np.asarray(episode["wrist_extrinsics"][frame], np.float32),
                    np.asarray(episode["wrist_intrinsics"][frame], np.float32),
                )
                front.append(view_tensor(episode["front_rgb"][frame], front_points, pose, False))
                wrist.append(view_tensor(episode["wrist_rgb"][frame], wrist_points, pose, True))
                normalized_state = np.concatenate(((pose[:3] - FRONT_CENTER) / FRONT_SCALE, pose[3:]))
                state.append(normalized_state.astype(np.float32))
                target.append(((final_xyz - pose[:3]) / POSITION_SCALE).astype(np.float32))
                episode_ids.append(episode_index)
                distance_to_release.append(release_index - frame)
    return tuple(torch.from_numpy(np.stack(v)) for v in (front, wrist, state, target)) + (
        np.asarray(episode_ids), np.asarray(distance_to_release),
    )


class ViewEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class TerminalResidualExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = ViewEncoder()
        self.wrist = ViewEncoder()
        self.head = nn.Sequential(
            nn.Linear(48 * 4 * 4 * 2 + 7, 256), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3),
        )

    def forward(self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.front(front), self.wrist(wrist), state), 1))


def set_deterministic(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_model(data, train_mask: np.ndarray, steps: int, seed: int) -> TerminalResidualExpert:
    set_deterministic(seed)
    model = TerminalResidualExpert().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    train_ids = torch.from_numpy(np.flatnonzero(train_mask)).long()
    generator = torch.Generator().manual_seed(seed)
    front, wrist, state, target = data
    model.train()
    for _ in range(steps):
        selected = train_ids[torch.randint(len(train_ids), (64,), generator=generator)]
        f = front[selected].cuda(non_blocking=True)
        w = wrist[selected].cuda(non_blocking=True)
        s = state[selected].cuda(non_blocking=True)
        y = target[selected].cuda(non_blocking=True)
        brightness = 0.92 + 0.16 * torch.rand((len(selected), 1, 1, 1), generator=generator)
        f[:, :3] = (f[:, :3] * brightness.cuda()).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness.cuda()).clamp(0, 1)
        prediction = model(f, w, s)
        loss = F.smooth_l1_loss(prediction, y, beta=0.05) + 0.2 * F.mse_loss(prediction, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model: TerminalResidualExpert, data, ids: np.ndarray) -> np.ndarray:
    front, wrist, state, _ = data
    outputs = []
    for start in range(0, len(ids), 128):
        selected = torch.from_numpy(ids[start:start+128]).long()
        outputs.append(model(front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()).cpu().numpy())
    return np.concatenate(outputs) * POSITION_SCALE


def stats(mm: np.ndarray) -> dict[str, float]:
    return {
        "mean_mm": float(mm.mean()), "median_mm": float(np.median(mm)),
        "p90_mm": float(np.percentile(mm, 90)), "max_mm": float(mm.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    front, wrist, state, target, episode_ids, distance = load_samples()
    data = (front, wrist, state, target)
    all_errors, near_errors, baseline_errors, folds = [], [], [], []
    for fold in range(4):
        train_mask = episode_ids % 4 != fold
        val_ids = np.flatnonzero(~train_mask)
        model = train_model(data, train_mask, int(args.steps), 20261061 + fold)
        predicted = predict(model, data, val_ids)
        actual = target[val_ids].numpy() * POSITION_SCALE
        mm = np.linalg.norm(predicted - actual, axis=1) * 1000.0
        baseline = np.linalg.norm(actual, axis=1) * 1000.0
        near = distance[val_ids] <= 16
        all_errors.extend(mm.tolist())
        near_errors.extend(mm[near].tolist())
        baseline_errors.extend(baseline.tolist())
        row = {
            "fold": fold,
            "validation_episodes": int(len(np.unique(episode_ids[val_ids]))),
            "all": stats(mm), "last_16_frames": stats(mm[near]), "current_pose_baseline": stats(baseline),
        }
        folds.append(row)
        print(json.dumps(row), flush=True)
    full_model = train_model(data, np.ones(len(episode_ids), bool), int(args.steps), 20261071)
    parameter_count = sum(p.numel() for p in full_model.parameters())
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-terminal-residual.v1",
        "state_dict": full_model.cpu().state_dict(),
        "parameter_count": int(parameter_count),
        "position_scale": float(POSITION_SCALE),
        "front_center": FRONT_CENTER,
        "front_scale": FRONT_SCALE,
        "wrist_local_scale": 0.25,
        "training_episode_indices": [0, 63],
        "training_frame_semantics": "post-grasp through pre-release, stride 4",
        "target_semantics": "same-demo actual release ee xyz residual",
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_terminal_residual.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-terminal-residual-cv.v1",
        "folds": folds,
        "cross_validated_all": stats(np.asarray(all_errors)),
        "cross_validated_last_16_frames": stats(np.asarray(near_errors)),
        "current_pose_baseline_all": stats(np.asarray(baseline_errors)),
        "samples": len(episode_ids),
        "episodes": 64,
        "neural_parameter_count": int(parameter_count),
        "optimization_episode_indices": [0, 63],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
