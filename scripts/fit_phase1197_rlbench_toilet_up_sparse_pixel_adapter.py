#!/usr/bin/env python3
"""Fit a 53-parameter pixel-level RGB-D contact adapter for ToiletSeatUp."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import pointcloud_from_depth_and_camera_params
from sparseroute_wam.models.toilet_grasp_ridge import ToiletGraspRidge


TASK = "toilet_seat_up"
TRAIN = tuple(range(64))
SELECTION = tuple(range(64, 72))


def grasp_target(episode) -> np.ndarray:
    gripper = np.asarray(episode["gripper"], np.float32)
    transition = np.flatnonzero((gripper[:-1] >= 0.5) & (gripper[1:] < 0.5))
    return np.asarray(episode["ee_pose"][int(transition[0] + 1), :3], np.float32)


def local_mean(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(
        padded[dy:dy + values.shape[0], dx:dx + values.shape[1]]
        for dy in range(3) for dx in range(3)
    ) / 9.0


def features(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    color = np.asarray(rgb, np.float32) / 255.0
    mean = local_mean(color)
    second = local_mean(color * color)
    std = np.sqrt(np.maximum(second - mean * mean, 0.0))
    intensity = color.mean(-1, keepdims=True)
    chroma = color.max(-1, keepdims=True) - color.min(-1, keepdims=True)
    red_green = color[..., 0:1] - color[..., 1:2]
    red_blue = color[..., 0:1] - color[..., 2:3]
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, rgb.shape[0]),
        np.linspace(-1.0, 1.0, rgb.shape[1]),
        indexing="ij",
    )
    z = np.nan_to_num(points[..., 2:3], nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([
        color, mean, std, intensity, chroma, red_green, red_blue,
        xx[..., None], yy[..., None], z,
    ], axis=-1).astype(np.float64)


def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as episode:
        rgb = episode["front_rgb"][0]
        points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0],
            episode["front_extrinsics"][0],
            episode["front_intrinsics"][0],
        )
        target = grasp_target(episode)
    return features(rgb, points), points, target


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.0
    return (x - mean) / scale, mean, scale


def fit_ridge(x: np.ndarray, y: np.ndarray, weights: np.ndarray, alpha: float) -> np.ndarray:
    x = np.c_[np.ones(len(x)), x]
    root = np.sqrt(weights)[:, None]
    regularizer = float(alpha) * np.eye(x.shape[1])
    regularizer[0, 0] = 0.0
    return np.linalg.solve((x * root).T @ (x * root) + regularizer,
                           (x * root).T @ (y * root[:, 0]))


def predict_one(feature, points, mean, scale, weights, top_k, correction):
    finite = np.all(np.isfinite(points), axis=-1)
    valid = finite & (points[..., 2] >= 0.90) & (points[..., 2] <= 1.06)
    x = (feature[valid] - mean) / scale
    score = np.c_[np.ones(len(x)), x] @ weights
    order = np.argsort(score)[::-1]
    world = points[valid][order]
    anchor = world[0]
    coherent = world[np.linalg.norm(world[:, :2] - anchor[:2], axis=1) <= 0.035]
    selected = coherent[:max(1, int(top_k))]
    return np.median(selected[:, :2], axis=0) + correction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-ridge", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / TASK / "variation0"
    train = [load_episode(root / f"episode{i}.npz") for i in TRAIN]
    selection = [load_episode(root / f"episode{i}.npz") for i in SELECTION]
    rng = np.random.default_rng(20260907)
    x_rows, y_rows, w_rows, positive_offsets = [], [], [], []
    for feature, points, target in train:
        finite = np.all(np.isfinite(points), axis=-1)
        valid = finite & (points[..., 2] >= 0.90) & (points[..., 2] <= 1.06)
        distance = np.linalg.norm(points[..., :2] - target[:2], axis=-1)
        distance[~valid] = np.inf
        positive_flat = np.argpartition(distance.reshape(-1), 5)[:5]
        positive_mask = np.zeros(distance.size, bool)
        positive_mask[positive_flat] = True
        valid_flat = np.flatnonzero(valid.reshape(-1) & ~positive_mask)
        negative_flat = rng.choice(valid_flat, size=min(500, len(valid_flat)), replace=False)
        flat_feature = feature.reshape(-1, feature.shape[-1])
        x_rows.extend([flat_feature[positive_flat], flat_feature[negative_flat]])
        y_rows.extend([np.ones(5), np.zeros(len(negative_flat))])
        w_rows.extend([
            np.full(5, 0.5 / 5),
            np.full(len(negative_flat), 0.5 / max(len(negative_flat), 1)),
        ])
        positive_points = points.reshape(-1, 3)[positive_flat]
        positive_offsets.append(target[:2] - np.median(positive_points[:, :2], axis=0))
    x = np.concatenate(x_rows)
    y = np.concatenate(y_rows)
    sample_weights = np.concatenate(w_rows)
    x, mean, scale = standardize(x)
    correction = np.median(np.stack(positive_offsets), axis=0)
    ridge = ToiletGraspRidge(args.base_ridge)
    base_predictions = np.stack([
        ridge.predict(
            np.asarray(np.load(root / f"episode{i}.npz")["front_rgb"][0]),
            p,
        )[:2]
        for i, (_, p, _) in zip(SELECTION, selection)
    ])
    targets = np.stack([t[:2] for _, _, t in selection])
    trials = []
    for alpha in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        classifier = fit_ridge(x, y, sample_weights, alpha)
        for top_k in (1, 3, 5, 9, 15):
            pixel_predictions = np.stack([
                predict_one(f, p, mean, scale, classifier, top_k, correction)
                for f, p, _ in selection
            ])
            for blend in (0.25, 0.5, 0.75, 1.0):
                predictions = (
                    (1.0 - blend) * base_predictions + blend * pixel_predictions
                )
                errors = np.linalg.norm(predictions - targets, axis=1)
                trials.append({
                    "alpha": alpha, "top_k": top_k,
                    "pixel_blend_weight": blend,
                    "mean_xy_m": float(errors.mean()),
                    "median_xy_m": float(np.median(errors)),
                    "p90_xy_m": float(np.quantile(errors, 0.9)),
                    "maximum_xy_m": float(errors.max()),
                    "errors_m": errors.tolist(),
                })
    trials.sort(key=lambda row: (row["p90_xy_m"], row["mean_xy_m"]))
    best = trials[0]
    selected_classifier = fit_ridge(
        x, y, sample_weights, float(best["alpha"])
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact = args.out_dir / "toilet_up_sparse_pixel_adapter.npz"
    np.savez_compressed(
        artifact,
        feature_mean=mean.astype(np.float32),
        feature_scale=scale.astype(np.float32),
        classifier=selected_classifier.astype(np.float32),
        xy_correction=correction.astype(np.float32),
        top_k=np.asarray(best["top_k"], np.int64),
        route_offset_gate_m=np.asarray(0.0, np.float32),
        pixel_blend_weight=np.asarray(best["pixel_blend_weight"], np.float32),
        require_missing_handle=np.asarray(False, np.bool_),
        task=np.asarray(TASK),
        optimization_episode_min=np.asarray(0, np.int64),
        optimization_episode_max=np.asarray(63, np.int64),
        selection_episode_min=np.asarray(64, np.int64),
        selection_episode_max=np.asarray(71, np.int64),
        official_validation_used=np.asarray(False),
        sealed_test_used=np.asarray(False),
    )
    result = {
        "schema": "sparseroute-wam.rlbench-phase1197-toilet-up-sparse-pixel-selection.v1",
        "optimization_episode_indices": [0, 63], "selection_episode_indices": [64, 71],
        "development_episode_indices_loaded": False,
        "official_validation_used": False, "sealed_test_used": False,
        "artifact": str(artifact),
        "adapter_parameter_count": int(
            selected_classifier.size + mean.size + scale.size
            + correction.size + 3
        ),
        "train_xy_correction_m": correction.tolist(),
        "base_ridge_errors_m": np.linalg.norm(
            base_predictions - targets, axis=1
        ).tolist(),
        "best": best, "top10": trials[:10],
    }
    output = args.out_dir / "selection.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
