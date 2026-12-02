#!/usr/bin/env python3
"""Train a train-only sparse carry-state endpoint expert for PutUmbrella."""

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

from sparseroute_wam.models.put_carry_endpoint_expert import (
    SCHEMA,
    TASK,
    SparsePutCarryEndpoint,
)


def transitions(gripper: np.ndarray) -> tuple[int, int]:
    closed = np.flatnonzero(gripper < 0.5)
    close_at = int(closed[0]) if len(closed) else len(gripper) - 1
    opened = np.flatnonzero(
        (np.arange(len(gripper)) > close_at) & (gripper >= 0.5)
    )
    release_at = int(opened[0]) if len(opened) else len(gripper) - 1
    return close_at, release_at


def build_split(
    episode_indices: range,
    feature_root: Path,
    route_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    visuals, phases, targets, episodes = [], [], [], []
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
            visuals.append(features[index].reshape(-1))
            phases.append([(release_at - index) / 40.0])
            targets.append(ee_pose[release_at, :3] - ee_pose[index, :3])
            episodes.append(episode)
    return tuple(
        np.asarray(value, dtype)
        for value, dtype in (
            (visuals, np.float32),
            (phases, np.float32),
            (targets, np.float32),
            (episodes, np.int64),
        )
    )


@torch.inference_mode()
def evaluate(model, loader, target_mean, target_scale, device):
    errors, baseline, route_counts = [], [], np.zeros(model.experts, np.int64)
    model.eval()
    for visual, phase, target in loader:
        visual, phase, target = visual.to(device), phase.to(device), target.to(device)
        pred_z, routes, _ = model(visual, phase)
        pred = pred_z * target_scale + target_mean
        errors.append(torch.linalg.vector_norm(pred - target, dim=-1))
        baseline.append(torch.linalg.vector_norm(target_mean - target, dim=-1))
        for route in routes.cpu().numpy().reshape(-1):
            route_counts[int(route)] += 1
    error = torch.cat(errors)
    base = torch.cat(baseline)
    return {
        "endpoint_mean_error_m": float(error.mean()),
        "endpoint_median_error_m": float(error.median()),
        "endpoint_p90_error_m": float(torch.quantile(error, 0.9)),
        "mean_target_baseline_error_m": float(base.mean()),
        "within_10mm": float((error <= 0.010).float().mean()),
        "within_20mm": float((error <= 0.020).float().mean()),
        "route_counts": route_counts.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = build_split(range(0, 56), args.feature_cache_root, args.route_root)
    holdout = build_split(range(56, 64), args.feature_cache_root, args.route_root)
    visual_mean = train[0].mean(0); visual_scale = train[0].std(0).clip(1e-3)
    phase_mean = train[1].mean(0); phase_scale = train[1].std(0).clip(1e-3)
    target_mean = train[2].mean(0); target_scale_np = train[2].std(0).clip(1e-3)

    def tensors(values):
        return TensorDataset(*(
            torch.from_numpy(value) for value in (
                (values[0] - visual_mean) / visual_scale,
                (values[1] - phase_mean) / phase_scale,
                values[2],
            )
        ))

    train_loader = DataLoader(tensors(train), batch_size=args.batch_size, shuffle=True)
    holdout_loader = DataLoader(tensors(holdout), batch_size=512)
    model = SparsePutCarryEndpoint(
        train[0].shape[1], args.width, args.experts, args.top_k
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    target_mean_t = torch.from_numpy(target_mean).to(device)
    target_scale_t = torch.from_numpy(target_scale_np).to(device)
    iterator = iter(train_loader); history = []; best = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        try: visual, phase, target = next(iterator)
        except StopIteration: iterator = iter(train_loader); visual, phase, target = next(iterator)
        visual, phase, target = visual.to(device), phase.to(device), target.to(device)
        prediction_z, _, balance = model(visual, phase)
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
                    "target_mean": torch.from_numpy(target_mean),
                    "target_scale": torch.from_numpy(target_scale_np),
                },
                "state_dict": model.state_dict(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "history": history, "seed": args.seed,
            }
            temporary = args.output_dir / "endpoint_latest.pt.tmp"
            torch.save(payload, temporary); os.replace(temporary, args.output_dir / "endpoint_latest.pt")
            if metrics["endpoint_mean_error_m"] < best:
                best = metrics["endpoint_mean_error_m"]
                temporary = args.output_dir / "endpoint_best.pt.tmp"
                torch.save(payload, temporary); os.replace(temporary, args.output_dir / "endpoint_best.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-phase1228-put-carry-endpoint-training.v1",
        "train_episode_indices": [0, 55], "holdout_episode_indices": [56, 63],
        "train_samples": len(train[0]), "holdout_samples": len(holdout[0]),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "best_holdout_endpoint_mean_error_m": best, "history": history,
        "wall_seconds": time.monotonic() - started,
        "official_validation_used": False, "sealed_test_used": False,
        "simulator_privileged_state_used": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
