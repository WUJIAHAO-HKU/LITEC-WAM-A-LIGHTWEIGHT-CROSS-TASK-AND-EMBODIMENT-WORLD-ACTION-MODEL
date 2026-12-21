#!/usr/bin/env python3
"""Fit a train-only geometry-sparse ToiletSeatUp grasp adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)
from sparseroute_wam.models.toilet_grasp_ridge import toilet_grasp_features


def dual_ridge(features, targets, alpha):
    mean = features.mean(0)
    scale = features.std(0)
    scale[scale < 1e-6] = 1.0
    normalized = (features - mean) / scale
    target_mean = targets.mean(0)
    coefficient = normalized.T @ np.linalg.solve(
        normalized @ normalized.T + alpha * np.eye(len(normalized)), targets - target_mean
    )
    return mean, scale, coefficient, target_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = "toilet_seat_up"
    examples = []
    observations = []
    for index in range(72):
        with np.load(args.data_root / task / "variation0" / f"episode{index}.npz") as episode:
            closed = np.flatnonzero(np.asarray(episode["gripper"]) < 0.5)
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0], episode["wrist_extrinsics"][0], episode["wrist_intrinsics"][0]
            )
            examples.append((toilet_grasp_features(episode["front_rgb"][0], points),
                             np.asarray(episode["ee_pose"][int(closed[0])], np.float64)))
            observations.append((np.asarray(episode["front_rgb"][0]), np.asarray(episode["wrist_rgb"][0]),
                                 points, wrist_points))
    features = np.stack([x[0] for x in examples]).astype(np.float64)
    poses = np.stack([x[1] for x in examples]).astype(np.float64)
    targets = poses[:, :3]
    width = 81
    alpha = float(np.sqrt(10.0))
    small_mean, small_scale, small_coefficient, target_mean = dual_ridge(
        features[:64, :width], targets[:64], alpha
    )
    mean = features[:64].mean(0)
    scale = features[:64].std(0)
    scale[scale < 1e-6] = 1.0
    mean[:width], scale[:width] = small_mean, small_scale
    coefficient = np.zeros((features.shape[1], 3), np.float64)
    coefficient[:width] = small_coefficient
    quaternion_targets = poses[:, 3:7].copy()
    quaternion_targets[(quaternion_targets @ quaternion_targets[0]) < 0] *= -1
    orientation_mean, orientation_scale, orientation_coefficient, orientation_target_mean = dual_ridge(
        features[:64], quaternion_targets[:64], 1000.0
    )
    predicted = (features[64:] - mean) / scale @ coefficient + target_mean
    route_predictions = []
    for index in range(64, 72):
        route = RLBenchTrajectoryRoute(args.data_root, (task,), max_train_episode_index=63,
                                       max_route_candidates=3)
        selected = route.select(task, *observations[index])
        route_predictions.append(selected.ee_pose[selected.alignment_index, :3] + selected.translation_offset)
    route_predictions = np.asarray(route_predictions, np.float64)
    delta = predicted - route_predictions
    delta[:, 2] = 0.0
    norm = np.linalg.norm(delta[:, :2], axis=1, keepdims=True)
    delta[:, :2] *= np.minimum(1.0, 0.035 / np.maximum(norm, 1e-9))
    fused = route_predictions + delta
    errors = np.linalg.norm(fused[:, :2] - targets[64:, :2], axis=1)
    residual = targets[64:, :2] - fused[:, :2]
    position_bias_xy = residual.mean(0)
    calibrated_fused = fused.copy()
    calibrated_fused[:, :2] += position_bias_xy
    calibrated_errors = np.linalg.norm(
        calibrated_fused[:, :2] - targets[64:, :2], axis=1
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("sparseroute-wam.rlbench-toilet-grasp-ridge.v1"),
        feature_mean=mean.astype(np.float32), feature_scale=scale.astype(np.float32),
        coefficient=coefficient.astype(np.float32), target_mean=target_mean.astype(np.float32),
        orientation_feature_mean=orientation_mean.astype(np.float32),
        orientation_feature_scale=orientation_scale.astype(np.float32),
        orientation_coefficient=orientation_coefficient.astype(np.float32),
        orientation_target_mean=orientation_target_mean.astype(np.float32),
        orientation_alpha=np.asarray(1000.0, np.float32),
        orientation_blend=np.asarray(0.25, np.float32),
        position_bias_xy=position_bias_xy.astype(np.float32),
        alpha=np.asarray(alpha, np.float32), max_runtime_shift_m=np.asarray(0.05, np.float32),
        optimization_episode_indices=np.asarray([0, 63], np.int64),
        selection_episode_indices=np.asarray([64, 71], np.int64),
        official_validation_used=np.asarray(False), sealed_test_used=np.asarray(False),
    )
    report = {
        "schema": "sparseroute-wam.rlbench-phase1168-toilet-geometry-ridge.v1",
        "active_feature_dimensions": width,
        "total_feature_dimensions": int(features.shape[1]),
        "alpha": alpha,
        "orientation_alpha": 1000.0,
        "orientation_blend": 0.25,
        "selection_mean_xy_mm": float(errors.mean() * 1000),
        "selection_max_xy_mm": float(errors.max() * 1000),
        "per_selection_episode_xy_mm": (errors * 1000).round(3).tolist(),
        "selection_residual_xy_mean_mm": (residual.mean(0) * 1000).round(3).tolist(),
        "selection_residual_xy_median_mm": (np.median(residual, axis=0) * 1000).round(3).tolist(),
        "selection_calibrated_mean_xy_mm": float(calibrated_errors.mean() * 1000),
        "selection_calibrated_max_xy_mm": float(calibrated_errors.max() * 1000),
        "per_selection_episode_calibrated_xy_mm": (calibrated_errors * 1000).round(3).tolist(),
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
