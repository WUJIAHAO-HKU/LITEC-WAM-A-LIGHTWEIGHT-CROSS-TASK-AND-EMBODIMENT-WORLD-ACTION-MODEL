#!/usr/bin/env python3
"""Fit and select a bounded train-only CloseMicrowave RGB-D contact ridge."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.close_microwave_contact_ridge import (
    close_microwave_contact_features,
)
from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)


def episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def dual_ridge(features: np.ndarray, targets: np.ndarray, alpha: float):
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


def bounded_fusion(predicted: np.ndarray, route: np.ndarray, cap: float) -> np.ndarray:
    delta = predicted - route
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1.0, cap / np.maximum(norm, 1e-9))
    return route + delta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = "close_microwave"
    examples = {}
    for path in args.data_root.glob(f"{task}/variation0/episode*.npz"):
        index = episode_index(path)
        if index > 71:
            continue
        with np.load(path) as episode:
            length = min(len(episode["ee_pose"]), len(episode["gripper"]))
            if length < 2:
                continue
            alignment_index = max(1, length // 2)
            front_points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0], episode["wrist_extrinsics"][0], episode["wrist_intrinsics"][0]
            )
            examples[index] = (
                close_microwave_contact_features(episode["front_rgb"][0], front_points),
                np.asarray(episode["ee_pose"][alignment_index, :3], np.float64),
                np.asarray(episode["front_rgb"][0]), front_points,
                np.asarray(episode["wrist_rgb"][0]), wrist_points,
            )
    if set(examples) != set(range(72)):
        raise RuntimeError(f"missing train/selection episodes: {sorted(set(range(72)) - set(examples))}")

    features = np.stack([examples[i][0] for i in range(72)]).astype(np.float64)
    targets = np.stack([examples[i][1] for i in range(72)]).astype(np.float64)
    route_model = RLBenchTrajectoryRoute(
        args.data_root, (task,), max_train_episode_index=63, max_route_candidates=3
    )
    route_predictions = []
    selected_routes = []
    for i in range(64, 72):
        rgb, points, wrist_rgb, wrist_points = examples[i][2:]
        selected = route_model.select(task, rgb, wrist_rgb, points, wrist_points)
        route_predictions.append(
            selected.ee_pose[selected.alignment_index, :3] + selected.translation_offset
        )
        selected_routes.append(selected.path.name)
        route_model.reset()
    route_predictions = np.asarray(route_predictions, np.float64)
    baseline_error = np.linalg.norm(route_predictions - targets[64:], axis=1)

    candidates = []
    fits = {}
    for alpha in (0.1, 0.316227766, 1.0, 3.16227766, 10.0, 31.6227766):
        fit = dual_ridge(features[:64], targets[:64], alpha)
        mean, scale, coefficient, target_mean = fit
        predicted = (features[64:] - mean) / scale @ coefficient + target_mean
        fits[alpha] = fit
        for cap in (0.02, 0.03, 0.04, 0.05, 0.06):
            fused = bounded_fusion(predicted, route_predictions, cap)
            error = np.linalg.norm(fused - targets[64:], axis=1)
            candidates.append({
                "alpha": alpha, "max_runtime_shift_m": cap,
                "mean_error_m": float(error.mean()),
                "median_error_m": float(np.median(error)),
                "p90_error_m": float(np.quantile(error, 0.9)),
            })
    best = min(candidates, key=lambda x: (x["mean_error_m"], x["p90_error_m"]))
    alpha = float(best["alpha"])
    cap = float(best["max_runtime_shift_m"])
    mean, scale, coefficient, target_mean = fits[alpha]
    predicted = (features[64:] - mean) / scale @ coefficient + target_mean
    fused = bounded_fusion(predicted, route_predictions, cap)
    fused_error = np.linalg.norm(fused - targets[64:], axis=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("sparseroute-wam.rlbench-close-microwave-contact-ridge.v1"),
        feature_mean=mean.astype(np.float32), feature_scale=scale.astype(np.float32),
        coefficient=coefficient.astype(np.float32), target_mean=target_mean.astype(np.float32),
        alpha=np.asarray(alpha, np.float32), max_runtime_shift_m=np.asarray(cap, np.float32),
        optimization_episode_indices=np.asarray([0, 63], np.int64),
        selection_episode_indices=np.asarray([64, 71], np.int64),
        official_validation_used=np.asarray(False), sealed_test_used=np.asarray(False),
    )
    report = {
        "schema": "sparseroute-wam.rlbench-phase716-close-microwave-contact-ridge-fit.v1",
        "artifact": str(args.output), "selected": best,
        "selection_baseline_mean_error_m": float(baseline_error.mean()),
        "selection_fused_mean_error_m": float(fused_error.mean()),
        "selection_fused_median_error_m": float(np.median(fused_error)),
        "selection_fused_p90_error_m": float(np.quantile(fused_error, 0.9)),
        "per_episode_baseline_error_m": baseline_error.tolist(),
        "per_episode_fused_error_m": fused_error.tolist(),
        "selected_routes": selected_routes,
        "candidate_grid": candidates,
        "official_validation_used": False, "sealed_test_used": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
