#!/usr/bin/env python3
"""Train a compact terminal RGB-D correction expert on top of frozen Plug v2."""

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
DATA = ROOT / "data/rlbench_mt15_rgbd_plug_trainselect_v1/plug_charger_in_power_supply/variation0"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_phase1260_rlbench_plug_final_pose_keypoint as keypoint  # noqa: E402
import fit_phase1289_plug_demo_aligned_endpoint as demo  # noqa: E402
import train_phase1293_plug_terminal_residual as terminal  # noqa: E402


SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)
CORRECTION_SCALE = np.float32(0.05)


class TerminalEndpointCorrection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = terminal.ViewEncoder()
        self.wrist = terminal.ViewEncoder()
        self.head = nn.Sequential(
            nn.Linear(48 * 4 * 4 * 2 + 10, 256), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3),
        )

    def forward(self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.front(front), self.wrist(wrist), state), 1))


def frozen_v2_endpoints() -> np.ndarray:
    inputs, _, _, _, _, _, _ = demo.load_train()
    source = torch.load(SOURCE, map_location="cpu")
    model = keypoint.TinyKeypointUNet().cuda().eval()
    model.load_state_dict(source["state_dict"])
    uv, axis = demo.predict(model, torch.from_numpy(inputs))
    geometry = {k: np.asarray(v, np.float32) for k, v in source["geometry"].items()}
    return np.stack([
        keypoint.apply_geometry(geometry, keypoint.calibration_feature(uv[i], axis[i]))
        for i in range(64)
    ]).astype(np.float32)


def load_samples():
    endpoints = frozen_v2_endpoints()
    front, wrist, state, target, episode_ids, distance = [], [], [], [], [], []
    episode_target_error = []
    for episode_index in range(64):
        with np.load(DATA / f"episode{episode_index}.npz", allow_pickle=False) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            release = np.flatnonzero(np.diff(gripper) > 0.5) + 1
            if len(release) != 1:
                raise ValueError(f"episode{episode_index}: expected one release")
            release_index = int(release[0])
            final_xyz = np.asarray(episode["ee_pose"][release_index, :3], np.float32)
            frames = list(range(max(0, release_index - 24), release_index, 2))
            if frames[-1] != release_index - 1:
                frames.append(release_index - 1)
            correction = final_xyz - endpoints[episode_index]
            episode_target_error.append(float(np.linalg.norm(correction) * 1000.0))
            for frame in frames:
                pose = np.asarray(episode["ee_pose"][frame], np.float32)
                front_points = terminal.pointcloud_from_depth(
                    np.asarray(episode["front_depth"][frame], np.float32),
                    np.asarray(episode["front_extrinsics"][frame], np.float32),
                    np.asarray(episode["front_intrinsics"][frame], np.float32),
                )
                wrist_points = terminal.pointcloud_from_depth(
                    np.asarray(episode["wrist_depth"][frame], np.float32),
                    np.asarray(episode["wrist_extrinsics"][frame], np.float32),
                    np.asarray(episode["wrist_intrinsics"][frame], np.float32),
                )
                front.append(terminal.view_tensor(episode["front_rgb"][frame], front_points, pose, False))
                wrist.append(terminal.view_tensor(episode["wrist_rgb"][frame], wrist_points, pose, True))
                pose_state = np.concatenate(
                    ((pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE, pose[3:])
                )
                endpoint_delta = (endpoints[episode_index] - pose[:3]) / 0.10
                state.append(np.concatenate((pose_state, endpoint_delta)).astype(np.float32))
                target.append((correction / CORRECTION_SCALE).astype(np.float32))
                episode_ids.append(episode_index)
                distance.append(release_index - frame)
    tensors = tuple(torch.from_numpy(np.stack(value)) for value in (front, wrist, state, target))
    return tensors + (
        np.asarray(episode_ids), np.asarray(distance), np.asarray(episode_target_error), endpoints,
    )


def train_model(data, train_mask: np.ndarray, steps: int, seed: int) -> TerminalEndpointCorrection:
    terminal.set_deterministic(seed)
    model = TerminalEndpointCorrection().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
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
        brightness = (0.94 + 0.12 * torch.rand((len(selected), 1, 1, 1), generator=generator)).cuda()
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        prediction = model(f, w, s)
        loss = F.smooth_l1_loss(prediction, y, beta=0.03) + 0.25 * F.mse_loss(prediction, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, data, ids: np.ndarray) -> np.ndarray:
    front, wrist, state, _ = data
    outputs = []
    for start in range(0, len(ids), 128):
        selected = torch.from_numpy(ids[start:start+128]).long()
        outputs.append(model(front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()).cpu().numpy())
    return np.concatenate(outputs) * CORRECTION_SCALE


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_mm": float(values.mean()), "median_mm": float(np.median(values)),
        "p90_mm": float(np.percentile(values, 90)), "max_mm": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    front, wrist, state, target, episode_ids, distance, episode_baseline, endpoints = load_samples()
    data = (front, wrist, state, target)
    all_errors, last8_errors, folds = [], [], []
    for fold in range(4):
        train_mask = episode_ids % 4 != fold
        val_ids = np.flatnonzero(~train_mask)
        model = train_model(data, train_mask, int(args.steps), 20261081 + fold)
        prediction = predict(model, data, val_ids)
        actual = target[val_ids].numpy() * CORRECTION_SCALE
        error = np.linalg.norm(prediction - actual, axis=1) * 1000.0
        near = distance[val_ids] <= 8
        all_errors.extend(error.tolist())
        last8_errors.extend(error[near].tolist())
        val_episodes = np.unique(episode_ids[val_ids])
        row = {
            "fold": fold, "validation_episodes": int(len(val_episodes)),
            "corrected_all": stats(error), "corrected_last_8_frames": stats(error[near]),
            "frozen_v2_baseline_episode": stats(episode_baseline[val_episodes]),
        }
        folds.append(row)
        print(json.dumps(row), flush=True)
    full_model = train_model(data, np.ones(len(episode_ids), bool), int(args.steps), 20261091)
    parameter_count = sum(p.numel() for p in full_model.parameters())
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-terminal-endpoint-correction.v1",
        "state_dict": full_model.cpu().state_dict(),
        "parameter_count": int(parameter_count),
        "correction_scale": float(CORRECTION_SCALE),
        "maximum_correction_m": 0.015,
        "base_endpoint_checkpoint": str(SOURCE),
        "training_episode_indices": [0, 63],
        "training_frame_semantics": "last 24 pre-release frames, stride 2",
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_terminal_endpoint_correction.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-terminal-endpoint-correction-cv.v1",
        "folds": folds,
        "cross_validated_all": stats(np.asarray(all_errors)),
        "cross_validated_last_8_frames": stats(np.asarray(last8_errors)),
        "frozen_v2_baseline_episode": stats(episode_baseline),
        "samples": len(episode_ids), "episodes": 64,
        "neural_parameter_count": int(parameter_count),
        "optimization_episode_indices": [0, 63],
        "official_validation_used": False, "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
