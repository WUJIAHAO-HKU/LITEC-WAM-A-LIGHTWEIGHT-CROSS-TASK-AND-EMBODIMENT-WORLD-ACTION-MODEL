#!/usr/bin/env python3
"""Fit and select the train-only PutUmbrella endpoint adapter."""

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
    put_umbrella_endpoint_features,
    put_umbrella_endpoint_grasp_xy,
    umbrella_handle_grasp_point,
    umbrella_stand_top_measurement,
)


TASK = "put_umbrella_in_umbrella_stand"
ENDPOINT_OFFSET_M = 0.04
ENDPOINT_RADIUS_M = 0.035
CLASSIFIER_ALPHA = 1.0
REGRESSION_ALPHA = 100.0


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    regularizer = float(alpha) * np.eye(design.shape[1])
    regularizer[0, 0] = 0.0
    weights = np.linalg.solve(
        design.T @ design + regularizer, design.T @ y
    )
    return mean.astype(np.float32), scale.astype(np.float32), weights.astype(np.float32)


def load_observation(path: Path):
    with np.load(path) as episode:
        rgb = np.asarray(episode["front_rgb"][0], np.uint8)
        wrist = np.asarray(episode["wrist_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0],
            episode["front_extrinsics"][0],
            episode["front_intrinsics"][0],
        )
        target = pixel.grasp_target(episode)[:2]
    return rgb, wrist, points, target


def regression_feature(
    rgb: np.ndarray,
    points: np.ndarray,
    measured,
    sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, positive, negative, centre, axis, skew, count, ratio = measured
    direction = float(sign) * axis
    perpendicular = np.asarray([-direction[1], direction[0]], np.float32)
    handle, opposite = (
        (positive, negative) if sign > 0.0 else (negative, positive)
    )
    stand = umbrella_stand_top_measurement(rgb, points)
    scene = np.zeros(2, np.float32)
    if stand is not None:
        delta = stand[:2] - centre
        scene = np.asarray(
            [delta @ direction, delta @ perpendicular], np.float32
        )
    feature = np.concatenate([
        handle - opposite,
        handle + opposite,
        np.asarray(
            [abs(skew), np.log(max(count, 1)), np.log(max(ratio, 1.0))],
            np.float32,
        ),
        centre,
        direction,
        scene,
    ]).astype(np.float32)
    return feature, centre, direction, perpendicular


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / TASK / "variation0"

    classifier_x, classifier_y = [], []
    regression_x, regression_y = [], []
    omitted_train = []
    for index in range(64):
        rgb, _, points, target = load_observation(root / f"episode{index}.npz")
        measured = put_umbrella_endpoint_features(
            rgb, points, ENDPOINT_OFFSET_M, ENDPOINT_RADIUS_M
        )
        if measured is None:
            omitted_train.append(index)
            continue
        classifier_feature, _, _, centre, axis, *_ = measured
        sign = 1.0 if float((target - centre) @ axis) >= 0.0 else -1.0
        feature, centre, direction, perpendicular = regression_feature(
            rgb, points, measured, sign
        )
        delta = target - centre
        classifier_x.append(classifier_feature)
        classifier_y.append(sign)
        regression_x.append(feature)
        regression_y.append([delta @ direction, delta @ perpendicular])

    classifier_mean, classifier_scale, classifier_weights = fit_ridge(
        np.stack(classifier_x), np.asarray(classifier_y), CLASSIFIER_ALPHA
    )
    regression_mean, regression_scale, regression_weights = fit_ridge(
        np.stack(regression_x), np.asarray(regression_y), REGRESSION_ALPHA
    )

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
    rows = []
    for index in range(64, 72):
        rgb, wrist, points, target = load_observation(root / f"episode{index}.npz")
        selected = route.select(TASK, rgb, wrist, points, None)
        route_xy = (
            selected.ee_pose[selected.alignment_index, :2]
            + selected.translation_offset[:2]
        )
        handle = umbrella_handle_grasp_point(
            rgb, points,
            reference_xyz=selected.ee_pose[selected.alignment_index, :3],
        )
        endpoint_xy = put_umbrella_endpoint_grasp_xy(
            rgb, points, ENDPOINT_OFFSET_M, ENDPOINT_RADIUS_M,
            classifier_mean, classifier_scale, classifier_weights,
            regression_mean, regression_scale, regression_weights,
        )
        activated = handle is None and endpoint_xy is not None
        prediction = endpoint_xy if activated else route_xy
        measured = put_umbrella_endpoint_features(
            rgb, points, ENDPOINT_OFFSET_M, ENDPOINT_RADIUS_M
        )
        sign_correct = None
        if measured is not None:
            feature, _, _, centre, axis, *_ = measured
            score = classifier_weights[0] + (
                (feature - classifier_mean) / classifier_scale
            ) @ classifier_weights[1:]
            predicted_sign = 1.0 if float(score) >= 0.0 else -1.0
            true_sign = 1.0 if float((target - centre) @ axis) >= 0.0 else -1.0
            sign_correct = predicted_sign == true_sign
        rows.append({
            "episode_index": index,
            "handle_detected": handle is not None,
            "endpoint_available": endpoint_xy is not None,
            "endpoint_activated": activated,
            "endpoint_sign_correct": sign_correct,
            "route_error_m": float(np.linalg.norm(route_xy - target)),
            "selected_error_m": float(np.linalg.norm(prediction - target)),
        })

    errors = np.asarray([row["selected_error_m"] for row in rows])
    available_signs = [
        row["endpoint_sign_correct"] for row in rows
        if row["endpoint_sign_correct"] is not None
    ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    artifact = args.out_root / "put_endpoint_adapter.npz"
    np.savez(
        artifact,
        endpoint_offset_m=np.asarray(ENDPOINT_OFFSET_M, np.float32),
        endpoint_radius_m=np.asarray(ENDPOINT_RADIUS_M, np.float32),
        classifier_mean=classifier_mean,
        classifier_scale=classifier_scale,
        classifier_weights=classifier_weights,
        regression_mean=regression_mean,
        regression_scale=regression_scale,
        regression_weights=regression_weights,
        require_missing_handle=np.asarray(True, np.bool_),
        optimization_episode_min=np.asarray(0, np.int64),
        optimization_episode_max=np.asarray(63, np.int64),
        selection_episode_min=np.asarray(64, np.int64),
        selection_episode_max=np.asarray(71, np.int64),
    )
    parameter_count = int(
        classifier_mean.size + classifier_scale.size + classifier_weights.size
        + regression_mean.size + regression_scale.size + regression_weights.size
        + 2
    )
    result = {
        "schema": "sparseroute-wam.rlbench-phase802-put-endpoint-selection.v1",
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "development_episode_indices_loaded": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "shared_body_frozen": True,
        "adapter_parameter_count": parameter_count,
        "endpoint_offset_m": ENDPOINT_OFFSET_M,
        "endpoint_radius_m": ENDPOINT_RADIUS_M,
        "classifier_alpha": CLASSIFIER_ALPHA,
        "regression_alpha": REGRESSION_ALPHA,
        "omitted_training_episode_indices": omitted_train,
        "selection_endpoint_sign_accuracy": (
            float(np.mean(available_signs)) if available_signs else None
        ),
        "selection_mean_error_m": float(errors.mean()),
        "selection_p90_error_m": float(np.quantile(errors, 0.9)),
        "selection_max_error_m": float(errors.max()),
        "rows": rows,
    }
    temporary = args.out_root / "selection.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, args.out_root / "selection.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
