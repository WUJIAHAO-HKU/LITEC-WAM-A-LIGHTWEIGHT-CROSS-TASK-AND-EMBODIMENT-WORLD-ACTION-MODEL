#!/usr/bin/env python3
"""Fit a bounded train-only TakeUmbrella RGB-D contact ridge."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)
from sparseroute_wam.models.toilet_grasp_ridge import toilet_grasp_features


def episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def dual_ridge(features, targets, alpha):
    mean = features.mean(0)
    scale = features.std(0)
    scale[scale < 1e-6] = 1.0
    normalized = (features - mean) / scale
    target_mean = targets.mean(0)
    centered = targets - target_mean
    coefficient = normalized.T @ np.linalg.solve(
        normalized @ normalized.T + alpha * np.eye(len(normalized)), centered
    )
    return mean, scale, coefficient, target_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = "take_umbrella_out_of_umbrella_stand"
    examples = {}
    for path in args.data_root.glob(f"{task}/variation0/episode*.npz"):
        index = episode_index(path)
        if index > 71:
            continue
        with np.load(path) as episode:
            closed = np.flatnonzero(np.asarray(episode["gripper"]) < 0.5)
            if not closed.size:
                continue
            # This task's cached demonstrations contain RGB but not depth.
            # Keep the adapter RGB-only and explicitly encode that contract in
            # the artifact so runtime point clouds cannot create train/deploy shift.
            front_rgb = np.asarray(episode["front_rgb"][0])
            wrist_rgb = np.asarray(episode["wrist_rgb"][0])
            if front_rgb.shape[:2] == (128, 128):
                front_rgb = front_rgb[::2, ::2]
            if wrist_rgb.shape[:2] == (128, 128):
                wrist_rgb = wrist_rgb[::2, ::2]
            points = np.zeros_like(front_rgb, dtype=np.float32)
            wrist_points = np.zeros_like(wrist_rgb, dtype=np.float32)
            examples[index] = (
                toilet_grasp_features(front_rgb, points),
                np.asarray(episode["ee_pose"][int(closed[0]), :3], np.float64),
                front_rgb, points, wrist_rgb, wrist_points,
            )
    if set(examples) != set(range(72)):
        raise RuntimeError(f"missing train/selection episodes: {sorted(set(range(72)) - set(examples))}")
    features = np.stack([examples[i][0] for i in range(72)]).astype(np.float64)
    targets = np.stack([examples[i][1] for i in range(72)]).astype(np.float64)
    alpha = float(np.sqrt(10.0))
    mean, scale, coefficient, target_mean = dual_ridge(features[:64], targets[:64], alpha)
    predicted = (features[64:] - mean) / scale @ coefficient + target_mean
    route_predictions = []
    for i in range(64, 72):
        rgb, points, wrist_rgb, wrist_points = examples[i][2:]
        route = RLBenchTrajectoryRoute(args.data_root, (task,), max_train_episode_index=63, max_route_candidates=3)
        selected = route.select(task, rgb, wrist_rgb, points, wrist_points)
        route_predictions.append(
            selected.ee_pose[selected.alignment_index, :3] + selected.translation_offset
        )
    route_predictions = np.asarray(route_predictions, np.float64)
    delta = predicted - route_predictions
    delta[:, 2] = 0.0
    norm = np.linalg.norm(delta[:, :2], axis=1, keepdims=True)
    delta[:, :2] *= np.minimum(1.0, 0.05 / np.maximum(norm, 1e-9))
    fused = route_predictions + delta
    baseline_error = np.linalg.norm(route_predictions[:, :2] - targets[64:, :2], axis=1)
    fused_error = np.linalg.norm(fused[:, :2] - targets[64:, :2], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("sparseroute-wam.rlbench-toilet-grasp-ridge.v1"),
        feature_mean=mean.astype(np.float32), feature_scale=scale.astype(np.float32),
        coefficient=coefficient.astype(np.float32), target_mean=target_mean.astype(np.float32),
        alpha=np.asarray(alpha, np.float32), max_runtime_shift_m=np.asarray(0.05, np.float32),
        rgb_only=np.asarray(True),
        optimization_episode_indices=np.asarray([0, 63], np.int64),
        selection_episode_indices=np.asarray([64, 71], np.int64),
        official_validation_used=np.asarray(False), sealed_test_used=np.asarray(False),
    )
    report = {
        "schema": "sparseroute-wam.rlbench-phase1192-take-umbrella-grasp-ridge-fit.v1",
        "artifact": str(args.output), "alpha": alpha, "max_runtime_shift_m": 0.05,
        "selection_baseline_mean_xy_m": float(baseline_error.mean()),
        "selection_fused_mean_xy_m": float(fused_error.mean()),
        "selection_fused_median_xy_m": float(np.median(fused_error)),
        "selection_fused_p90_xy_m": float(np.quantile(fused_error, 0.9)),
        "per_episode_fused_xy_m": fused_error.tolist(),
        "official_validation_used": False, "sealed_test_used": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
