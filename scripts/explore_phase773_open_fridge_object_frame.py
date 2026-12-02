#!/usr/bin/env python3
"""Train/selection-only audit of compact OpenFridge object-frame features."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "open_fridge"


def index(path: Path) -> int:
    return int(re.search(r"episode(\d+)", path.name).group(1))


def masked_statistics(points: np.ndarray, mask: np.ndarray) -> list[float]:
    values = points[mask]
    if len(values) < 8:
        return [0.0] * 25
    q = np.quantile(values, (0.05, 0.25, 0.50, 0.75, 0.95), axis=0)
    return [
        float(len(values) / mask.size),
        *values.mean(0).tolist(),
        *values.std(0).tolist(),
        *q.T.reshape(-1).tolist(),
        float(np.linalg.det(np.cov(values[:, :2].T))),
        float(np.trace(np.cov(values[:, :2].T))),
        float(np.ptp(values[:, 0])),
    ]


def features(rgb: np.ndarray, points: np.ndarray, grid: int) -> np.ndarray:
    rgb = np.asarray(rgb, np.float32)
    points = np.asarray(points, np.float32)
    finite = np.all(np.isfinite(points), axis=-1)
    workspace = (
        finite
        & (points[..., 0] > 0.05) & (points[..., 0] < 0.70)
        & (points[..., 1] > -0.40) & (points[..., 1] < 0.65)
        & (points[..., 2] > 1.10) & (points[..., 2] < 1.42)
    )
    grey = rgb.mean(-1)
    chroma = rgb.max(-1) - rgb.min(-1)
    result: list[float] = []
    masks = [workspace]
    for lo, hi in ((15, 60), (35, 100), (60, 130), (90, 180), (130, 240)):
        for maximum_chroma in (12, 30, 60):
            masks.append(workspace & (grey >= lo) & (grey <= hi) & (chroma <= maximum_chroma))
    for mask in masks:
        result.extend(masked_statistics(points, mask))
    height, width = workspace.shape
    for gy in range(grid):
        y0, y1 = gy * height // grid, (gy + 1) * height // grid
        for gx in range(grid):
            x0, x1 = gx * width // grid, (gx + 1) * width // grid
            mask = workspace[y0:y1, x0:x1]
            values = points[y0:y1, x0:x1][mask]
            colors = rgb[y0:y1, x0:x1][mask]
            if len(values) < 3:
                result.extend([0.0] * 9)
            else:
                result.extend([
                    float(len(values) / mask.size),
                    *np.median(values, axis=0).tolist(),
                    *values.std(axis=0).tolist(),
                    float(colors.mean() / 255.0),
                    float((colors.max(-1) - colors.min(-1)).mean() / 255.0),
                ])
    return np.asarray(result, np.float32)


def dual_ridge(x, y, alpha):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.0
    normalized = (x - mean) / scale
    target_mean = y.mean(0)
    coefficient = normalized.T @ np.linalg.solve(
        normalized @ normalized.T + alpha * np.eye(len(normalized)),
        y - target_mean,
    )
    return mean, scale, coefficient, target_mean


def main():
    examples = {}
    for path in DATA.glob(f"{TASK}/variation0/episode*.npz"):
        episode = index(path)
        if episode > 71:
            continue
        with np.load(path) as item:
            close = np.flatnonzero(np.asarray(item["gripper"]) < 0.5)
            if not close.size:
                continue
            front_points = pointcloud_from_depth_and_camera_params(
                item["front_depth"][0], item["front_extrinsics"][0], item["front_intrinsics"][0]
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                item["wrist_depth"][0], item["wrist_extrinsics"][0], item["wrist_intrinsics"][0]
            )
            examples[episode] = {
                "rgb": np.asarray(item["front_rgb"][0]),
                "points": front_points,
                "wrist_rgb": np.asarray(item["wrist_rgb"][0]),
                "wrist_points": wrist_points,
                "target": np.asarray(item["ee_pose"][int(close[0]), :3], np.float64),
            }
    train = [i for i in range(64) if i in examples]
    selection = list(range(64, 72))
    route_predictions = []
    retrieval = []
    targets = np.stack([examples[i]["target"] for i in selection])
    for i in selection:
        item = examples[i]
        route = RLBenchTrajectoryRoute(DATA, (TASK,), max_train_episode_index=63, max_route_candidates=3)
        selected = route.select(
            TASK, item["rgb"], item["wrist_rgb"], item["points"], item["wrist_points"]
        )
        route_predictions.append(
            selected.ee_pose[selected.alignment_index, :3] + selected.translation_offset
        )
        retrieval.append(float(selected.retrieval_distance))
    route_predictions = np.asarray(route_predictions, np.float64)
    baseline = np.linalg.norm(route_predictions[:, :2] - targets[:, :2], axis=1)
    records = []
    for grid in (2, 4, 8):
        x_train = np.stack([features(examples[i]["rgb"], examples[i]["points"], grid) for i in train]).astype(np.float64)
        x_selection = np.stack([features(examples[i]["rgb"], examples[i]["points"], grid) for i in selection]).astype(np.float64)
        y_train = np.stack([examples[i]["target"] for i in train])
        for alpha in (0.1, 1.0, 3.16227766, 10.0, 31.6227766, 100.0):
            mean, scale, coefficient, target_mean = dual_ridge(x_train, y_train, alpha)
            prediction = (x_selection - mean) / scale @ coefficient + target_mean
            for fusion in (0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0):
                fused = route_predictions + fusion * (prediction - route_predictions)
                error = np.linalg.norm(fused[:, :2] - targets[:, :2], axis=1)
                records.append({
                    "grid": grid, "alpha": alpha, "fusion": fusion,
                    "mean_xy_m": float(error.mean()),
                    "median_xy_m": float(np.median(error)),
                    "p90_xy_m": float(np.quantile(error, 0.9)),
                    "wins": int(np.sum(error < baseline)),
                    "per_episode_xy_m": error.tolist(),
                })
    ranked = sorted(records, key=lambda row: (row["mean_xy_m"], row["p90_xy_m"], -row["wins"]))
    payload = {
        "schema": "sparseroute-wam.rlbench-phase773-open-fridge-object-frame-exploration.v1",
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "valid_optimization_episodes": train,
        "selection_episodes": selection,
        "baseline_mean_xy_m": float(baseline.mean()),
        "baseline_per_episode_xy_m": baseline.tolist(),
        "retrieval_distance": retrieval,
        "top10": ranked[:10],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    out = ROOT / "results/phase773_rlbench_open_fridge_object_frame_exploration/summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
