#!/usr/bin/env python3
"""Train-only RGB-D grasp regression study for PutUmbrella.

Fits tiny dual-ridge and kernel-ridge adapters on episodes 0--63 and chooses
hyperparameters on episodes 64--71.  Development and official splits are not
loaded by this script.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


TASK = "put_umbrella_in_umbrella_stand"
TRAIN = tuple(range(64))
SELECTION = tuple(range(64, 72))


def grasp_target(episode: np.lib.npyio.NpzFile) -> np.ndarray:
    gripper = np.asarray(episode["gripper"], dtype=np.float32)
    transitions = np.flatnonzero((gripper[:-1] >= 0.5) & (gripper[1:] < 0.5))
    index = int(transitions[0] + 1 if transitions.size else np.argmin(gripper))
    return np.asarray(episode["ee_pose"][index, :3], dtype=np.float32)


def pooled_features(episode: np.lib.npyio.NpzFile, grid: int) -> np.ndarray:
    rgb = np.asarray(episode["front_rgb"][0], dtype=np.float32) / 255.0
    depth = np.asarray(episode["front_depth"][0], dtype=np.float32)
    height, width = depth.shape
    if height % grid or width % grid:
        raise ValueError(f"image shape {(height, width)} is not divisible by grid {grid}")
    block_h, block_w = height // grid, width // grid
    rgb = rgb.reshape(grid, block_h, grid, block_w, 3).mean((1, 3))
    depth_valid = np.isfinite(depth) & (depth > 0.0)
    fill = float(np.median(depth[depth_valid]))
    depth = np.where(depth_valid, depth, fill)
    depth = depth.reshape(grid, block_h, grid, block_w).mean((1, 3))
    # Per-image depth centering preserves object geometry while removing the
    # fixed camera-to-table offset.
    depth = depth - np.median(depth)
    return np.concatenate([rgb.reshape(-1), depth.reshape(-1)]).astype(np.float64)


def standardize(train: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(0)
    scale = train.std(0)
    keep = scale > 1e-5
    train = (train[:, keep] - mean[keep]) / scale[keep]
    query = (query[:, keep] - mean[keep]) / scale[keep]
    norm = np.sqrt(train.shape[1])
    return train / norm, query / norm


def dual_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray,
               alpha: float) -> np.ndarray:
    kernel = train_x @ train_x.T
    weights = np.linalg.solve(
        kernel + float(alpha) * np.eye(len(train_x)), train_y
    )
    return (query_x @ train_x.T) @ weights


def rbf_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray,
              alpha: float, gamma_scale: float) -> np.ndarray:
    train_d2 = np.maximum(
        np.sum(train_x * train_x, 1)[:, None]
        + np.sum(train_x * train_x, 1)[None]
        - 2.0 * train_x @ train_x.T,
        0.0,
    )
    nonzero = train_d2[train_d2 > 1e-12]
    gamma = float(gamma_scale) / max(float(np.median(nonzero)), 1e-8)
    kernel = np.exp(-gamma * train_d2)
    weights = np.linalg.solve(
        kernel + float(alpha) * np.eye(len(train_x)), train_y
    )
    query_d2 = np.maximum(
        np.sum(query_x * query_x, 1)[:, None]
        + np.sum(train_x * train_x, 1)[None]
        - 2.0 * query_x @ train_x.T,
        0.0,
    )
    return np.exp(-gamma * query_d2) @ weights


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    xy = np.linalg.norm(prediction[:, :2] - target[:, :2], axis=1)
    xyz = np.linalg.norm(prediction - target, axis=1)
    z = np.abs(prediction[:, 2] - target[:, 2])
    return {
        "mean_xy_m": float(xy.mean()),
        "median_xy_m": float(np.median(xy)),
        "p90_xy_m": float(np.quantile(xy, 0.9)),
        "mean_z_m": float(z.mean()),
        "p90_z_m": float(np.quantile(z, 0.9)),
        "mean_xyz_m": float(xyz.mean()),
        "maximum_xyz_m": float(xyz.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    task_root = args.data_root / TASK / "variation0"
    payloads = {}
    for index in TRAIN + SELECTION:
        path = task_root / f"episode{index}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        payloads[index] = np.load(path)
    train_y = np.stack([grasp_target(payloads[index]) for index in TRAIN]).astype(np.float64)
    selection_y = np.stack(
        [grasp_target(payloads[index]) for index in SELECTION]
    ).astype(np.float64)
    target_mean = train_y.mean(0)
    centred_y = train_y - target_mean
    trials = []
    for grid in (8, 16, 32):
        raw_train = np.stack([pooled_features(payloads[index], grid) for index in TRAIN])
        raw_selection = np.stack(
            [pooled_features(payloads[index], grid) for index in SELECTION]
        )
        train_x, selection_x = standardize(raw_train, raw_selection)
        for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
            prediction = target_mean + dual_ridge(
                train_x, centred_y, selection_x, alpha
            )
            trials.append({
                "method": "dual_ridge", "grid": grid, "alpha": alpha,
                "gamma_scale": None, **metrics(prediction, selection_y),
            })
            for gamma_scale in (0.25, 0.5, 1.0, 2.0, 4.0):
                prediction = target_mean + rbf_ridge(
                    train_x, centred_y, selection_x, alpha, gamma_scale
                )
                trials.append({
                    "method": "rbf_ridge", "grid": grid, "alpha": alpha,
                    "gamma_scale": gamma_scale,
                    **metrics(prediction, selection_y),
                })
    for episode in payloads.values():
        episode.close()
    trials.sort(key=lambda row: (row["p90_xy_m"], row["mean_xy_m"], row["mean_z_m"]))
    result = {
        "schema": "sparseroute-wam.rlbench-phase795-put-grasp-regression-selection.v1",
        "task": TASK,
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "development_episode_indices_loaded": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "best": trials[0],
        "top10": trials[:10],
        "all_trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, args.out)
    print(json.dumps({"best": result["best"], "top5": trials[:5]}, indent=2))


if __name__ == "__main__":
    main()
