#!/usr/bin/env python3
"""Select and serialize a train-only sparse pixel grasp adapter for PutUmbrella."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import analyze_phase798_put_pixel_xy_adapter as pixel
from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
)


TASK = "put_umbrella_in_umbrella_stand"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / TASK / "variation0"
    train = [pixel.load_episode(root / f"episode{i}.npz") for i in range(64)]
    selection = [pixel.load_episode(root / f"episode{i}.npz") for i in range(64, 72)]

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
    x, mean, scale = pixel.standardize(x)
    correction = np.median(np.stack(positive_offsets), axis=0)
    classifier = pixel.fit_ridge(x, y, sample_weights, alpha=0.1)
    pixel_predictions = np.stack([
        pixel.predict_one(f, p, mean, scale, classifier, 9, correction)
        for f, p, _ in selection
    ])

    route = RLBenchTrajectoryRoute(
        args.data_root,
        (TASK,),
        max_train_episode_index=63,
        grid_size=16,
        umbrella_grasp_alignment=True,
        umbrella_grasp_alignment_tasks=(TASK,),
        put_grasp_yaw_alignment=True,
        put_body_route_alignment=True,
        put_body_rank1_translation_threshold_m=0.06,
        put_body_rank2_axis_threshold_rad=0.01,
        put_body_rank2_translation_threshold_m=0.06,
    )
    route_predictions, route_offset_norms, targets = [], [], []
    for episode_index in range(64, 72):
        with np.load(root / f"episode{episode_index}.npz") as episode:
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            selected = route.select(
                TASK, episode["front_rgb"][0], episode["wrist_rgb"][0], points, None
            )
            prediction = (
                selected.ee_pose[selected.alignment_index, :3]
                + selected.translation_offset
            )
            targets.append(pixel.grasp_target(episode)[:2])
            route_predictions.append(prediction[:2])
            route_offset_norms.append(float(np.linalg.norm(selected.translation_offset[:2])))
    targets = np.stack(targets)
    route_predictions = np.stack(route_predictions)
    route_offset_norms = np.asarray(route_offset_norms)

    trials = []
    for threshold in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20):
        gate = route_offset_norms >= threshold
        for blend in (0.5, 0.75, 1.0):
            prediction = route_predictions.copy()
            prediction[gate] = (
                (1.0 - blend) * route_predictions[gate]
                + blend * pixel_predictions[gate]
            )
            errors = np.linalg.norm(prediction - targets, axis=1)
            trials.append({
                "route_offset_gate_m": threshold,
                "pixel_blend_weight": blend,
                "activated_episode_indices": [
                    index for index, active in zip(range(64, 72), gate) if active
                ],
                "mean_xy_m": float(errors.mean()),
                "median_xy_m": float(np.median(errors)),
                "p90_xy_m": float(np.quantile(errors, 0.9)),
                "maximum_xy_m": float(errors.max()),
                "errors_m": errors.tolist(),
            })
    trials.sort(key=lambda row: (row["p90_xy_m"], row["mean_xy_m"], row["maximum_xy_m"]))
    best = trials[0]
    args.out_root.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_root / "put_sparse_pixel_adapter.npz",
        feature_mean=mean.astype(np.float32),
        feature_scale=scale.astype(np.float32),
        classifier=classifier.astype(np.float32),
        xy_correction=correction.astype(np.float32),
        top_k=np.asarray(9, np.int64),
        route_offset_gate_m=np.asarray(best["route_offset_gate_m"], np.float32),
        pixel_blend_weight=np.asarray(best["pixel_blend_weight"], np.float32),
        require_missing_handle=np.asarray(True, np.bool_),
        optimization_episode_min=np.asarray(0, np.int64),
        optimization_episode_max=np.asarray(63, np.int64),
        selection_episode_min=np.asarray(64, np.int64),
        selection_episode_max=np.asarray(71, np.int64),
    )
    result = {
        "schema": "sparseroute-wam.rlbench-phase799-put-sparse-pixel-selection.v1",
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "development_episode_indices_loaded": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "adapter_parameter_count": int(classifier.size + mean.size + scale.size + correction.size + 3),
        "pixel_adapter_alpha": 0.1,
        "pixel_adapter_top_k": 9,
        "require_missing_handle": True,
        "route_offset_norms_m": route_offset_norms.tolist(),
        "route_errors_m": np.linalg.norm(route_predictions - targets, axis=1).tolist(),
        "pixel_errors_m": np.linalg.norm(pixel_predictions - targets, axis=1).tolist(),
        "best": best,
        "top10": trials[:10],
    }
    temporary = args.out_root / "selection.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, args.out_root / "selection.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
