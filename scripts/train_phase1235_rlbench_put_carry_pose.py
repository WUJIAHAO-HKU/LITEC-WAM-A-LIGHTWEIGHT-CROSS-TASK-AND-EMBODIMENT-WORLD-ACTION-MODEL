#!/usr/bin/env python3
"""Train a train-only sparse SE(3) carry endpoint expert for PutUmbrella."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from sparseroute_wam.models.put_carry_pose_expert import (
    SCHEMA,
    TASK,
    SparsePutCarryPose,
)


def transitions(gripper: np.ndarray) -> tuple[int, int]:
    closed = np.flatnonzero(gripper < 0.5)
    close_at = int(closed[0]) if len(closed) else len(gripper) - 1
    opened = np.flatnonzero(
        (np.arange(len(gripper)) > close_at) & (gripper >= 0.5)
    )
    release_at = int(opened[0]) if len(opened) else len(gripper) - 1
    return close_at, release_at


def quaternion_multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.asarray(
        [
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ],
        np.float32,
    )


def relative_rotvec_xyzw(destination: np.ndarray, source: np.ndarray) -> np.ndarray:
    source = np.asarray(source, np.float32)
    destination = np.asarray(destination, np.float32)
    source = source / max(float(np.linalg.norm(source)), 1e-8)
    destination = destination / max(float(np.linalg.norm(destination)), 1e-8)
    inverse = np.asarray([-source[0], -source[1], -source[2], source[3]], np.float32)
    delta = quaternion_multiply_xyzw(destination, inverse)
    delta = delta / max(float(np.linalg.norm(delta)), 1e-8)
    if delta[3] < 0.0:
        delta = -delta
    vector_norm = float(np.linalg.norm(delta[:3]))
    if vector_norm < 1e-8:
        return np.zeros(3, np.float32)
    angle = 2.0 * np.arctan2(vector_norm, float(np.clip(delta[3], -1.0, 1.0)))
    return (delta[:3] * (angle / vector_norm)).astype(np.float32)


def build_split(
    episode_indices: range,
    feature_root: Path,
    route_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    visuals, phases, states, targets, episodes = [], [], [], [], []
    for episode in episode_indices:
        feature_path = (
            feature_root / TASK / "variation_0" / f"episode_{episode:03d}.npy"
        )
        route_path = route_root / TASK / "variation0" / f"episode{episode}.npz"
        features = np.asarray(np.load(feature_path, mmap_mode="r"), np.float32)
        with np.load(route_path, allow_pickle=False) as payload:
            ee_pose = np.asarray(payload["ee_pose"], np.float32)
            gripper = np.asarray(payload["gripper"], np.float32)
        if len(features) != len(ee_pose):
            raise ValueError(f"feature/route mismatch for episode {episode}")
        close_at, release_at = transitions(gripper)
        first = max(close_at + 8, release_at - 40)
        last = max(first, release_at - 8)
        for index in range(first, last + 1, 4):
            if gripper[index] >= 0.5:
                continue
            position_delta = ee_pose[release_at, :3] - ee_pose[index, :3]
            rotation_delta = relative_rotvec_xyzw(
                ee_pose[release_at, 3:7], ee_pose[index, 3:7]
            )
            visuals.append(features[index].reshape(-1))
            phases.append([(release_at - index) / 40.0])
            state = ee_pose[index].copy()
            state[3:7] /= max(float(np.linalg.norm(state[3:7])), 1e-8)
            if state[6] < 0.0:
                state[3:7] *= -1.0
            states.append(state)
            targets.append(np.concatenate((position_delta, rotation_delta)))
            episodes.append(episode)
    return tuple(
        np.asarray(value, dtype)
        for value, dtype in (
            (visuals, np.float32),
            (phases, np.float32),
            (states, np.float32),
            (targets, np.float32),
            (episodes, np.int64),
        )
    )


@torch.inference_mode()
def evaluate(model, loader, target_mean, target_scale, device):
    position_errors, rotation_errors = [], []
    position_baseline, rotation_baseline = [], []
    route_counts = np.zeros(model.experts, np.int64)
    model.eval()
    for visual, phase, state, target in loader:
        visual, phase, state, target = (
            visual.to(device), phase.to(device), state.to(device), target.to(device)
        )
        pred_z, routes, _ = model(visual, phase, state)
        pred = pred_z * target_scale + target_mean
        position_errors.append(torch.linalg.vector_norm(pred[:, :3] - target[:, :3], dim=-1))
        rotation_errors.append(torch.linalg.vector_norm(pred[:, 3:] - target[:, 3:], dim=-1))
        position_baseline.append(torch.linalg.vector_norm(target_mean[:3] - target[:, :3], dim=-1))
        rotation_baseline.append(torch.linalg.vector_norm(target_mean[3:] - target[:, 3:], dim=-1))
        for route in routes.cpu().numpy().reshape(-1):
            route_counts[int(route)] += 1
    pos = torch.cat(position_errors)
    rot = torch.cat(rotation_errors)
    pos_base = torch.cat(position_baseline)
    rot_base = torch.cat(rotation_baseline)
    return {
        "endpoint_mean_error_m": float(pos.mean()),
        "endpoint_median_error_m": float(pos.median()),
        "orientation_mean_error_rad": float(rot.mean()),
        "orientation_median_error_rad": float(rot.median()),
        "mean_target_position_baseline_error_m": float(pos_base.mean()),
        "mean_target_orientation_baseline_error_rad": float(rot_base.mean()),
        "within_20mm_10deg": float(((pos <= 0.020) & (rot <= np.deg2rad(10.0))).float().mean()),
        "selection_objective": float(pos.mean() + 0.05 * rot.mean()),
        "route_counts": route_counts.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = build_split(range(0, 56), args.feature_cache_root, args.route_root)
    holdout = build_split(range(56, 64), args.feature_cache_root, args.route_root)
    visual_mean = train[0].mean(0); visual_scale = train[0].std(0).clip(1e-3)
    phase_mean = train[1].mean(0); phase_scale = train[1].std(0).clip(1e-3)
    state_mean = train[2].mean(0); state_scale = train[2].std(0).clip(1e-3)
    target_mean = train[3].mean(0); target_scale_np = train[3].std(0).clip(1e-3)

    def tensors(values):
        return TensorDataset(*(
            torch.from_numpy(value) for value in (
                (values[0] - visual_mean) / visual_scale,
                (values[1] - phase_mean) / phase_scale,
                (values[2] - state_mean) / state_scale,
                values[3],
            )
        ))

    train_loader = DataLoader(tensors(train), batch_size=args.batch_size, shuffle=True)
    holdout_loader = DataLoader(tensors(holdout), batch_size=512)
    model = SparsePutCarryPose(
        train[0].shape[1], args.width, args.experts, args.top_k
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    target_mean_t = torch.from_numpy(target_mean).to(device)
    target_scale_t = torch.from_numpy(target_scale_np).to(device)
    iterator = iter(train_loader); history = []; best = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        try: visual, phase, state, target = next(iterator)
        except StopIteration: iterator = iter(train_loader); visual, phase, state, target = next(iterator)
        visual, phase, state, target = (
            visual.to(device), phase.to(device), state.to(device), target.to(device)
        )
        prediction_z, _, balance = model(visual, phase, state)
        target_z = (target - target_mean_t) / target_scale_t
        loss = F.smooth_l1_loss(prediction_z, target_z) + 0.01 * balance
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, holdout_loader, target_mean_t, target_scale_t, device)
            row = {"step": step, "train_loss": float(loss), **metrics}
            history.append(row); print(json.dumps(row), flush=True)
            payload = {
                "schema": SCHEMA, "task": TASK,
                "source_split": "train_0_55", "selection_split": "offline_holdout_56_63",
                "official_validation_used": False, "sealed_test_used": False,
                "simulator_privileged_state_used": False,
                "config": {"visual_dim": train[0].shape[1], "width": args.width,
                           "experts": args.experts, "top_k": args.top_k},
                "normalization": {
                    "visual_mean": torch.from_numpy(visual_mean),
                    "visual_scale": torch.from_numpy(visual_scale),
                    "phase_mean": torch.from_numpy(phase_mean),
                    "phase_scale": torch.from_numpy(phase_scale),
                    "state_mean": torch.from_numpy(state_mean),
                    "state_scale": torch.from_numpy(state_scale),
                    "target_mean": torch.from_numpy(target_mean),
                    "target_scale": torch.from_numpy(target_scale_np),
                },
                "state_dict": model.state_dict(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "history": history, "seed": args.seed,
            }
            temporary = args.output_dir / "pose_latest.pt.tmp"
            torch.save(payload, temporary); os.replace(temporary, args.output_dir / "pose_latest.pt")
            if metrics["selection_objective"] < best:
                best = metrics["selection_objective"]
                temporary = args.output_dir / "pose_best.pt.tmp"
                torch.save(payload, temporary); os.replace(temporary, args.output_dir / "pose_best.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-phase1235-put-carry-pose-training.v1",
        "train_episode_indices": [0, 55], "holdout_episode_indices": [56, 63],
        "train_samples": len(train[0]), "holdout_samples": len(holdout[0]),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "best_holdout_selection_objective": best, "history": history,
        "wall_seconds": time.monotonic() - started,
        "official_validation_used": False, "sealed_test_used": False,
        "simulator_privileged_state_used": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
