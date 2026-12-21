#!/usr/bin/env python3
"""Train-only diagnostic for held Plug geometry and final EE offset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    dark_tabletop_component_centers,
    pointcloud_from_depth_and_camera_params,
    quaternion_rotation_matrix_xyzw,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
ROUTES = ROOT / "data/rlbench_mt15_rgbd_pilot/plug_charger_in_power_supply/variation0"
GEOMETRY = Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1259_rlbench_plug_insertion_geometry"
)


def ridge(train_x, train_y, test_x, alpha):
    mean = train_x.mean(0)
    scale = np.maximum(train_x.std(0), 1e-5)
    design = (train_x - mean) / scale
    test = (test_x - mean) / scale
    target_mean = train_y.mean(0)
    weights = np.linalg.solve(
        design.T @ design + alpha * np.eye(design.shape[1]),
        design.T @ (train_y - target_mean),
    )
    return target_mean + test @ weights


features = []
targets = []
episodes = []
diagnostics = []
for episode_index in range(64):
    with np.load(ROUTES / f"episode{episode_index}.npz", allow_pickle=False) as route:
        gripper = np.asarray(route["gripper"], np.float32)
        release = np.flatnonzero((gripper[:-1] < 0.5) & (gripper[1:] >= 0.5)) + 1
        close = np.flatnonzero(gripper < 0.5)
        if not release.size or not close.size:
            continue
        insertion_index = int(release[0])
        carry_index = max(int(close[0]) + 8, insertion_index - 20)
        ee_pose = np.asarray(route["ee_pose"][carry_index], np.float32)
        wrist_points = pointcloud_from_depth_and_camera_params(
            route["wrist_depth"][carry_index],
            route["wrist_extrinsics"][carry_index],
            route["wrist_intrinsics"][carry_index],
        )
        centers = dark_tabletop_component_centers(
            route["wrist_rgb"][carry_index], wrist_points, z_min=0.75, z_max=1.05
        )
    near = [center for center in centers if np.linalg.norm(center - ee_pose[:3]) <= 0.20]
    if not near:
        diagnostics.append({"episode": episode_index, "reason": "no_near_dark_component"})
        continue
    held_center = min(near, key=lambda center: float(np.linalg.norm(center - ee_pose[:3])))
    rotation = quaternion_rotation_matrix_xyzw(ee_pose[3:7])
    held_local = rotation.T @ (held_center - ee_pose[:3])
    with np.load(GEOMETRY / f"episode{episode_index}.npz", allow_pickle=False) as geometry:
        socket_center = np.asarray(geometry["socket_hole_center"], np.float32)
        final_pose = np.asarray(geometry["final_insertion_waypoint_pose"], np.float32)
    # Local held-object geometry, current wrist attitude, and insertion direction.
    feature = np.concatenate(
        [held_local, rotation.reshape(-1), ee_pose[:3] - socket_center]
    ).astype(np.float64)
    features.append(feature)
    targets.append((final_pose[:3] - socket_center).astype(np.float64))
    episodes.append(episode_index)
    diagnostics.append(
        {
            "episode": episode_index,
            "carry_index": carry_index,
            "insertion_index": insertion_index,
            "held_center": held_center.tolist(),
            "held_local": held_local.tolist(),
        }
    )

x = np.stack(features)
y = np.stack(targets)
ids = np.asarray(episodes)
constant_predictions = np.empty_like(y)
ridge_predictions = {alpha: np.empty_like(y) for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)}
for fold in range(4):
    test = ids % 4 == fold
    train = ~test
    constant_predictions[test] = y[train].mean(0)
    for alpha in ridge_predictions:
        ridge_predictions[alpha][test] = ridge(x[train], y[train], x[test], alpha)


def metrics(prediction):
    error = np.linalg.norm(prediction - y, axis=1) * 1000.0
    return {
        "mean_mm": float(error.mean()),
        "median_mm": float(np.median(error)),
        "p90_mm": float(np.percentile(error, 90)),
        "max_mm": float(error.max()),
    }


report = {
    "schema": "sparseroute-wam.rlbench-plug-held-transform-diagnostic.v1",
    "optimization_episode_indices": [0, 63],
    "detected_episodes": len(ids),
    "missing_episodes": 64 - len(ids),
    "feature_dim": int(x.shape[1]),
    "constant_offset_cv": metrics(constant_predictions),
    "ridge_cv": {str(alpha): metrics(prediction) for alpha, prediction in ridge_predictions.items()},
    "policy_privileged_state_used": False,
    "training_supervision": ["socket_hole_center", "final_insertion_waypoint_pose"],
    "inference_candidate_inputs": ["wrist_rgbd", "ee_pose", "predicted_socket_center"],
    "diagnostics": diagnostics,
}
print(json.dumps(report, indent=2))
