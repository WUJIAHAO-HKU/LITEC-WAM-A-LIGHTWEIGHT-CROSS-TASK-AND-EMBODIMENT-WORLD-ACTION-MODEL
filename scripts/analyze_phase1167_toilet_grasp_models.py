#!/usr/bin/env python3
"""Compare train-only tiny ToiletSeatUp grasp predictors on selection episodes 64--71."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)
from sparseroute_wam.models.toilet_grasp_ridge import toilet_grasp_features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot/toilet_seat_up/variation0"


def load():
    features, targets, observations = [], [], []
    for index in range(72):
        with np.load(DATA / f"episode{index}.npz") as episode:
            closed = np.flatnonzero(np.asarray(episode["gripper"]) < 0.5)
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
            )
            features.append(toilet_grasp_features(episode["front_rgb"][0], points))
            targets.append(np.asarray(episode["ee_pose"][int(closed[0]), :2], np.float64))
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0], episode["wrist_extrinsics"][0], episode["wrist_intrinsics"][0]
            )
            observations.append((np.asarray(episode["front_rgb"][0]),
                                 np.asarray(episode["wrist_rgb"][0]), points, wrist_points))
    route_predictions = []
    for index in range(64, 72):
        route = RLBenchTrajectoryRoute(ROOT / "data/rlbench_mt15_rgbd_pilot", ("toilet_seat_up",),
                                       max_train_episode_index=63, max_route_candidates=3)
        selected = route.select("toilet_seat_up", *observations[index])
        route_predictions.append(
            selected.ee_pose[selected.alignment_index, :2] + selected.translation_offset[:2]
        )
    return (np.asarray(features, np.float64), np.asarray(targets, np.float64),
            np.asarray(route_predictions, np.float64))


def metrics(pred, target):
    error = np.linalg.norm(pred - target, axis=1)
    return {
        "mean_mm": float(error.mean() * 1000),
        "median_mm": float(np.median(error) * 1000),
        "max_mm": float(error.max() * 1000),
        "per_episode_mm": (error * 1000).round(3).tolist(),
    }


def standardize(train, test):
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-6] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def ridge_predict(train_x, train_y, test_x, alpha):
    train_x, test_x = standardize(train_x, test_x)
    target_mean = train_y.mean(0)
    coef = train_x.T @ np.linalg.solve(
        train_x @ train_x.T + alpha * np.eye(len(train_x)), train_y - target_mean
    )
    return test_x @ coef + target_mean


def knn_predict(train_x, train_y, test_x, k):
    train_x, test_x = standardize(train_x, test_x)
    squared = ((test_x[:, None] - train_x[None]) ** 2).mean(-1)
    order = np.argsort(squared, axis=1)[:, :k]
    distance = np.take_along_axis(np.sqrt(squared), order, axis=1)
    weights = 1.0 / np.maximum(distance, 1e-8)
    return (train_y[order] * weights[..., None]).sum(1) / weights.sum(1, keepdims=True)


def pca_project(train_x, test_x, dim):
    train_x, test_x = standardize(train_x, test_x)
    _, _, vt = np.linalg.svd(train_x, full_matrices=False)
    basis = vt[:dim].T
    return train_x @ basis, test_x @ basis


def rbf_predict(train_x, train_y, test_x, alpha, gamma):
    train_x, test_x = standardize(train_x, test_x)
    train_d2 = ((train_x[:, None] - train_x[None]) ** 2).mean(-1)
    test_d2 = ((test_x[:, None] - train_x[None]) ** 2).mean(-1)
    kernel = np.exp(-gamma * train_d2)
    cross = np.exp(-gamma * test_d2)
    target_mean = train_y.mean(0)
    coef = np.linalg.solve(kernel + alpha * np.eye(len(train_x)), train_y - target_mean)
    return cross @ coef + target_mean


def main():
    x, y, route_select = load()
    x_train, x_select = x[:64], x[64:]
    y_train, y_select = y[:64], y[64:]
    candidates = {}

    def record(name, prediction):
        for cap in (0.01, 0.02, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07, 0.10):
            delta = prediction - route_select
            norm = np.linalg.norm(delta, axis=1, keepdims=True)
            fused = route_select + delta * np.minimum(1.0, cap / np.maximum(norm, 1e-9))
            candidates[f"{name}_cap{int(cap*1000)}"] = metrics(fused, y_select)
    for width_name, width in [("geometry", 81), ("full", x.shape[1])]:
        xt, xs = x_train[:, :width], x_select[:, :width]
        for alpha in [0.01, 0.1, 1.0, 3.1623, 10.0, 100.0, 1000.0]:
            name = f"ridge_{width_name}_a{alpha:g}"
            record(name, ridge_predict(xt, y_train, xs, alpha))
        for k in [1, 2, 3, 4, 6, 8]:
            name = f"knn_{width_name}_k{k}"
            record(name, knn_predict(xt, y_train, xs, k))
    for dim in [4, 8, 12, 16, 24, 32]:
        xt, xs = pca_project(x_train, x_select, dim)
        record(f"pca{dim}_ridge", ridge_predict(xt, y_train, xs, 10.0))
    for gamma in [0.001, 0.003, 0.01, 0.03, 0.1]:
        xt, xs = pca_project(x_train, x_select, 16)
        record(f"pca16_rbf_g{gamma:g}", rbf_predict(xt, y_train, xs, 0.1, gamma))
    ranking = sorted(candidates.items(), key=lambda kv: (kv[1]["mean_mm"], kv[1]["max_mm"]))
    report = {"selection_episodes": [64, 71], "ranking": [{"name": n, **m} for n, m in ranking]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
