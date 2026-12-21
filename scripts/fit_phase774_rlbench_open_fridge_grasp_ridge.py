#!/usr/bin/env python3
"""Fit two train-only OpenFridge object-frame ridge candidates."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.open_fridge_grasp_ridge import (
    open_fridge_object_frame_features,
)
from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)


def episode_index(path: Path) -> int:
    return int(re.search(r"episode(\d+)", path.name).group(1))


def dual_ridge(features, targets, alpha):
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-6] = 1.0
    normalized = (features - mean) / scale
    target_mean = targets.mean(0)
    coefficient = normalized.T @ np.linalg.solve(
        normalized @ normalized.T + alpha * np.eye(len(normalized)),
        targets - target_mean,
    )
    return mean, scale, coefficient, target_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = "open_fridge"
    examples = {}
    for path in args.data_root.glob(f"{task}/variation0/episode*.npz"):
        episode_id = episode_index(path)
        if episode_id > 71:
            continue
        with np.load(path) as episode:
            close = np.flatnonzero(np.asarray(episode["gripper"]) < 0.5)
            if not close.size:
                continue
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0], episode["wrist_extrinsics"][0],
                episode["wrist_intrinsics"][0],
            )
            examples[episode_id] = {
                "rgb": np.asarray(episode["front_rgb"][0]), "points": points,
                "wrist_rgb": np.asarray(episode["wrist_rgb"][0]),
                "wrist_points": wrist_points,
                "target": np.asarray(episode["ee_pose"][int(close[0]), :3], np.float64),
            }
    train = [i for i in range(64) if i in examples]
    selection = list(range(64, 72))
    if any(i not in examples for i in selection) or len(train) < 48:
        raise RuntimeError("insufficient optimization/selection OpenFridge episodes")
    route_predictions = []
    targets = np.stack([examples[i]["target"] for i in selection])
    for i in selection:
        item = examples[i]
        route = RLBenchTrajectoryRoute(
            args.data_root, (task,), max_train_episode_index=63,
            max_route_candidates=3,
        )
        selected = route.select(
            task, item["rgb"], item["wrist_rgb"], item["points"],
            item["wrist_points"],
        )
        route_predictions.append(
            selected.ee_pose[selected.alignment_index, :3]
            + selected.translation_offset
        )
    route_predictions = np.asarray(route_predictions, np.float64)
    baseline_error = np.linalg.norm(
        route_predictions[:, :2] - targets[:, :2], axis=1
    )
    configs = {
        "mean": {"grid": 2, "alpha": float(np.sqrt(10.0)), "fusion": 0.50},
        "broad": {"grid": 4, "alpha": 10.0, "fusion": 0.35},
    }
    report = {"baseline_mean_xy_m": float(baseline_error.mean()), "candidates": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, config in configs.items():
        features = np.stack([
            open_fridge_object_frame_features(
                examples[i]["rgb"], examples[i]["points"], config["grid"]
            ) for i in train
        ]).astype(np.float64)
        train_targets = np.stack([examples[i]["target"] for i in train])
        mean, scale, coefficient, target_mean = dual_ridge(
            features, train_targets, config["alpha"]
        )
        selected_features = np.stack([
            open_fridge_object_frame_features(
                examples[i]["rgb"], examples[i]["points"], config["grid"]
            ) for i in selection
        ]).astype(np.float64)
        predicted = (selected_features - mean) / scale @ coefficient + target_mean
        fused = route_predictions + config["fusion"] * (predicted - route_predictions)
        error = np.linalg.norm(fused[:, :2] - targets[:, :2], axis=1)
        artifact = args.output / f"open_fridge_grasp_ridge_{name}.npz"
        np.savez_compressed(
            artifact,
            schema=np.asarray("sparseroute-wam.rlbench-open-fridge-grasp-ridge.v1"),
            feature_mean=mean.astype(np.float32), feature_scale=scale.astype(np.float32),
            coefficient=coefficient.astype(np.float32), target_mean=target_mean.astype(np.float32),
            grid=np.asarray(config["grid"], np.int64),
            alpha=np.asarray(config["alpha"], np.float32),
            route_fusion=np.asarray(config["fusion"], np.float32),
            maximum_runtime_shift_m=np.asarray(0.05, np.float32),
            optimization_episode_indices=np.asarray([0, 63], np.int64),
            selection_episode_indices=np.asarray([64, 71], np.int64),
            official_validation_used=np.asarray(False),
            sealed_test_used=np.asarray(False),
        )
        report["candidates"][name] = {
            **config, "artifact": str(artifact),
            "selection_mean_xy_m": float(error.mean()),
            "selection_median_xy_m": float(np.median(error)),
            "selection_p90_xy_m": float(np.quantile(error, 0.9)),
            "selection_wins": int(np.sum(error < baseline_error)),
            "selection_per_episode_xy_m": error.tolist(),
        }
    report.update({
        "schema": "sparseroute-wam.rlbench-phase774-open-fridge-grasp-ridge-fit.v1",
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "valid_optimization_examples": len(train),
        "official_validation_used": False,
        "sealed_test_used": False,
    })
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
