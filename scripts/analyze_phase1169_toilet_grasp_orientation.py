#!/usr/bin/env python3
"""Evaluate train-only visual grasp-orientation prediction on episodes 64--71."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)
from sparseroute_wam.models.toilet_grasp_ridge import toilet_grasp_features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"


def ridge_predict(train_x, train_y, test_x, alpha):
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-6] = 1.0
    xt, xs = (train_x - mean) / scale, (test_x - mean) / scale
    ym = train_y.mean(0)
    coef = xt.T @ np.linalg.solve(xt @ xt.T + alpha * np.eye(len(xt)), train_y - ym)
    pred = xs @ coef + ym
    return pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-9)


def angle_deg(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(1)), 0, 1)))


features, targets, observations = [], [], []
for index in range(72):
    with np.load(DATA / "toilet_seat_up/variation0" / f"episode{index}.npz") as episode:
        closed = np.flatnonzero(np.asarray(episode["gripper"]) < 0.5)
        points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
        )
        wrist_points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0], episode["wrist_extrinsics"][0], episode["wrist_intrinsics"][0]
        )
        features.append(toilet_grasp_features(episode["front_rgb"][0], points))
        targets.append(np.asarray(episode["ee_pose"][int(closed[0]), 3:7], np.float64))
        observations.append((np.asarray(episode["front_rgb"][0]), np.asarray(episode["wrist_rgb"][0]),
                             points, wrist_points))
features, targets = np.asarray(features), np.asarray(targets)
reference = targets[0]
targets[(targets @ reference) < 0] *= -1
route_q = []
for index in range(64, 72):
    route = RLBenchTrajectoryRoute(DATA, ("toilet_seat_up",), max_train_episode_index=63,
                                   max_route_candidates=3)
    selected = route.select("toilet_seat_up", *observations[index])
    route_q.append(selected.ee_pose[selected.alignment_index, 3:7])
route_q = np.asarray(route_q)
print("baseline_deg", np.round(angle_deg(route_q, targets[64:]), 3).tolist(),
      "mean", round(float(angle_deg(route_q, targets[64:]).mean()), 3))
for width in [81, features.shape[1]]:
    for alpha in [0.1, 1.0, 3.1623, 10.0, 100.0, 1000.0]:
        prediction = ridge_predict(features[:64, :width], targets[:64], features[64:, :width], alpha)
        error = angle_deg(prediction, targets[64:])
        print("ridge", width, alpha, "deg", np.round(error, 3).tolist(),
              "mean", round(float(error.mean()), 3), "max", round(float(error.max()), 3))
        aligned = prediction.copy()
        aligned[(aligned * route_q).sum(1) < 0] *= -1
        for blend in [0.25, 0.5, 0.75]:
            fused = (1.0 - blend) * route_q + blend * aligned
            fused /= np.maximum(np.linalg.norm(fused, axis=1, keepdims=True), 1e-9)
            fused_error = angle_deg(fused, targets[64:])
            print("blend", width, alpha, blend, "deg", np.round(fused_error, 3).tolist(),
                  "mean", round(float(fused_error.mean()), 3), "max", round(float(fused_error.max()), 3))
