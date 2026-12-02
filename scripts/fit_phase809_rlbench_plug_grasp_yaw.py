#!/usr/bin/env python3
"""Fit a train-only, gripper-symmetry-aware Plug grasp-yaw adapter."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    dark_charger_measurement,
    dark_charger_patch_feature,
    pointcloud_from_depth_and_camera_params,
    quaternion_rotation_matrix_xyzw,
    silver_socket_measurement,
)


TASK = "plug_charger_in_power_supply"


def episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def grasp_index(gripper: np.ndarray) -> int:
    closed = np.flatnonzero(np.asarray(gripper, np.float32) < 0.5)
    if not closed.size:
        raise ValueError("Plug demonstration has no closed-gripper frame")
    return int(closed[0])


def yaw_from_quaternion(quaternion: np.ndarray) -> float:
    rotation = quaternion_rotation_matrix_xyzw(quaternion)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def symmetric_delta(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 0.5 * np.arctan2(
        np.sin(2.0 * (left - right)), np.cos(2.0 * (left - right))
    )


def make_design(train, query, components: int):
    train_base = np.stack([row["geometry"] for row in train])
    query_base = np.stack([row["geometry"] for row in query])
    patch_mean = np.zeros(768, np.float32)
    patch_components = np.zeros((0, 768), np.float32)
    if components:
        train_patch = np.stack([row["patch"] for row in train])
        query_patch = np.stack([row["patch"] for row in query])
        patch_mean = train_patch.mean(axis=0).astype(np.float32)
        _, _, right = np.linalg.svd(
            train_patch - patch_mean[None], full_matrices=False
        )
        patch_components = right[:components].astype(np.float32)
        train_base = np.concatenate(
            [train_base, (train_patch - patch_mean[None]) @ patch_components.T],
            axis=1,
        )
        query_base = np.concatenate(
            [query_base, (query_patch - patch_mean[None]) @ patch_components.T],
            axis=1,
        )
    return train_base, query_base, patch_mean, patch_components


def fit_predict(features, targets, query, alpha: float):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    design = np.concatenate(
        [(features - mean[None]) / scale[None], np.ones((len(features), 1))],
        axis=1,
    )
    query_design = np.concatenate(
        [(query - mean[None]) / scale[None], np.ones((len(query), 1))],
        axis=1,
    )
    weights = np.linalg.solve(
        design.T @ design + float(alpha) * np.eye(design.shape[1]),
        design.T @ targets,
    )
    return query_design @ weights, mean, scale, weights


def load_rows(data_root: Path):
    root = data_root / TASK / "variation0"
    rows = []
    missing = []
    for index in range(72):
        with np.load(root / f"episode{index}.npz") as episode:
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0],
                episode["wrist_extrinsics"][0],
                episode["wrist_intrinsics"][0],
            )
            charger = dark_charger_measurement(
                episode["wrist_rgb"][0], wrist_points
            )
            socket = silver_socket_measurement(
                episode["wrist_rgb"][0], wrist_points
            )
            patch = dark_charger_patch_feature(
                episode["wrist_rgb"][0], wrist_points
            )
            if charger is None or socket is None or patch is None:
                rows.append(None)
                missing.append(index)
                continue
            charger_center, charger_axis = charger
            socket_center, socket_axis = socket
            quaternion = episode["ee_pose"][
                grasp_index(episode["gripper"]), 3:7
            ]
            rows.append({
                "episode": index,
                "geometry": np.concatenate(
                    [charger_center, charger_axis, socket_center, socket_axis]
                ).astype(np.float32),
                "patch": patch.astype(np.float32),
                "yaw": yaw_from_quaternion(quaternion),
                "front_rgb": np.asarray(episode["front_rgb"][0]),
                "wrist_rgb": np.asarray(episode["wrist_rgb"][0]),
                "front_points": pointcloud_from_depth_and_camera_params(
                    episode["front_depth"][0],
                    episode["front_extrinsics"][0],
                    episode["front_intrinsics"][0],
                ),
                "wrist_points": wrist_points,
            })
    return rows, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, missing = load_rows(args.data_root)
    train = [row for row in rows[:64] if row is not None]
    selection = rows[64:72]
    if not all(row is not None for row in selection):
        raise RuntimeError("selection geometry must be complete")
    folds = np.arange(len(train)) % 8
    grid = []
    for components in (0, 4, 8, 16, 24):
        for alpha in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
            errors = []
            for fold in range(8):
                fit_rows = [row for i, row in enumerate(train) if folds[i] != fold]
                held_rows = [row for i, row in enumerate(train) if folds[i] == fold]
                features, query, _, _ = make_design(
                    fit_rows, held_rows, components
                )
                angles = np.asarray([row["yaw"] for row in fit_rows])
                targets = np.column_stack(
                    [np.cos(2.0 * angles), np.sin(2.0 * angles)]
                )
                prediction, _, _, _ = fit_predict(
                    features, targets, query, alpha
                )
                predicted_yaw = 0.5 * np.arctan2(
                    prediction[:, 1], prediction[:, 0]
                )
                held_yaw = np.asarray([row["yaw"] for row in held_rows])
                errors.extend(np.abs(symmetric_delta(predicted_yaw, held_yaw)))
            grid.append({
                "components": components,
                "alpha": alpha,
                "mean_error_rad": float(np.mean(errors)),
                "p90_error_rad": float(np.quantile(errors, 0.9)),
            })
    best = min(grid, key=lambda row: (row["mean_error_rad"], row["p90_error_rad"]))
    features, query, patch_mean, patch_components = make_design(
        train, selection, int(best["components"])
    )
    train_yaw = np.asarray([row["yaw"] for row in train])
    targets = np.column_stack(
        [np.cos(2.0 * train_yaw), np.sin(2.0 * train_yaw)]
    )
    prediction, feature_mean, feature_scale, weights = fit_predict(
        features, targets, query, float(best["alpha"])
    )
    predicted_yaw = 0.5 * np.arctan2(prediction[:, 1], prediction[:, 0])
    route = RLBenchTrajectoryRoute(
        args.data_root, (TASK,), max_train_episode_index=63, max_route_candidates=3
    )
    route_yaw = []
    for row in selection:
        selected = route.select(
            TASK,
            row["front_rgb"],
            row["wrist_rgb"],
            row["front_points"],
            row["wrist_points"],
        )
        route_yaw.append(
            yaw_from_quaternion(
                selected.ee_pose[selected.alignment_index, 3:7]
            )
        )
        route.reset()
    route_yaw = np.asarray(route_yaw)
    truth_yaw = np.asarray([row["yaw"] for row in selection])
    correction = symmetric_delta(predicted_yaw, route_yaw)
    threshold_grid = []
    for degrees in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60):
        threshold = float(np.deg2rad(degrees))
        mixed = route_yaw + np.where(
            np.abs(correction) >= threshold, correction, 0.0
        )
        errors = np.abs(symmetric_delta(mixed, truth_yaw))
        threshold_grid.append({
            "minimum_correction_degrees": degrees,
            "mean_error_rad": float(np.mean(errors)),
            "p90_error_rad": float(np.quantile(errors, 0.9)),
        })
    chosen = min(
        threshold_grid,
        key=lambda row: (row["mean_error_rad"], row["p90_error_rad"]),
    )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    stored_float_count = int(
        patch_mean.size + patch_components.size + feature_mean.size
        + feature_scale.size + weights.size
    )
    np.savez_compressed(
        output,
        schema=np.asarray("sparseroute-wam.rlbench-plug-grasp-yaw.v1"),
        patch_mean=patch_mean.astype(np.float32),
        patch_components=patch_components.astype(np.float32),
        feature_mean=feature_mean.astype(np.float32),
        feature_scale=feature_scale.astype(np.float32),
        regression_weights=weights.astype(np.float32),
        minimum_correction_rad=np.asarray(
            np.deg2rad(chosen["minimum_correction_degrees"]), np.float32
        ),
        optimization_episode_indices=np.asarray([0, 63], np.int64),
        selection_episode_indices=np.asarray([64, 71], np.int64),
        official_validation_used=np.asarray(False),
        sealed_test_used=np.asarray(False),
        trainable_parameter_count=np.asarray(weights.size, np.int64),
        stored_float_count=np.asarray(stored_float_count, np.int64),
    )
    report = {
        "schema": "sparseroute-wam.rlbench-phase809-plug-grasp-yaw-selection.v1",
        "protocol": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "closed_loop_gate_episode_indices": [72, 79],
            "official_validation_episode_indices": [80, 89],
            "official_validation_used": False,
            "sealed_test_used": False,
        },
        "training_valid_episodes": len(train),
        "training_missing_episodes": [i for i in missing if i <= 63],
        "pca_components": int(best["components"]),
        "ridge_alpha": float(best["alpha"]),
        "trainable_parameter_count": int(weights.size),
        "stored_float_count": stored_float_count,
        "minimum_correction_degrees": chosen["minimum_correction_degrees"],
        "nested_cv_mean_error_degrees": float(
            np.rad2deg(best["mean_error_rad"])
        ),
        "selection_baseline_mean_error_degrees": float(
            np.rad2deg(np.mean(np.abs(symmetric_delta(route_yaw, truth_yaw))))
        ),
        "selection_candidate_mean_error_degrees": float(
            np.rad2deg(chosen["mean_error_rad"])
        ),
        "selection_candidate_p90_error_degrees": float(
            np.rad2deg(chosen["p90_error_rad"])
        ),
    }
    (output.parent / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
