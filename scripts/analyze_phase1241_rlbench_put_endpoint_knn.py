#!/usr/bin/env python3
"""Select a train-only kNN endpoint router for PutUmbrella.

The fit split is episodes 0--55. Episodes 56--63 select k, and episodes
64--71 are a final offline selection audit. Official validation and sealed
test episodes are never loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_phase798_put_pixel_xy_adapter as pixel
from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
    put_umbrella_endpoint_features,
    umbrella_stand_top_measurement,
)


TASK = "put_umbrella_in_umbrella_stand"
FIT = tuple(range(56))
HOLDOUT = tuple(range(56, 64))
SELECTION = tuple(range(64, 72))
ENDPOINT_OFFSET_M = 0.04
ENDPOINT_RADIUS_M = 0.035


def load_row(root: Path, index: int) -> dict | None:
    with np.load(root / f"episode{index}.npz") as episode:
        rgb = np.asarray(episode["front_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0],
            episode["front_extrinsics"][0],
            episode["front_intrinsics"][0],
        )
        target = pixel.grasp_target(episode)[:2]
    measured = put_umbrella_endpoint_features(
        rgb, points, ENDPOINT_OFFSET_M, ENDPOINT_RADIUS_M
    )
    if measured is None:
        return None
    sign_feature, positive, negative, centre, axis, skew, count, ratio = measured
    true_sign = 1.0 if float((target - centre) @ axis) >= 0.0 else -1.0
    direction = true_sign * axis
    perpendicular = np.asarray([-direction[1], direction[0]], np.float32)
    handle, opposite = (
        (positive, negative) if true_sign > 0.0 else (negative, positive)
    )
    stand = umbrella_stand_top_measurement(rgb, points)
    scene = np.zeros(2, np.float32)
    if stand is not None:
        delta = stand[:2] - centre
        scene = np.asarray([delta @ direction, delta @ perpendicular], np.float32)
    regression_feature = np.concatenate(
        [
            handle - opposite,
            handle + opposite,
            np.asarray(
                [abs(skew), np.log(max(count, 1)), np.log(max(ratio, 1.0))],
                np.float32,
            ),
            centre,
            direction,
            scene,
        ]
    ).astype(np.float32)
    delta = target - centre
    local_target = np.asarray(
        [delta @ direction, delta @ perpendicular], np.float32
    )
    return {
        "index": index,
        "sign_feature": sign_feature,
        "regression_feature": regression_feature,
        "sign": true_sign,
        "centre": centre,
        "axis": axis,
        "target": target,
        "local_target": local_target,
        "positive": positive,
        "negative": negative,
        "skew": skew,
        "count": count,
        "ratio": ratio,
        "stand": stand,
    }


def standardizer(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(0)
    scale = values.std(0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def directed_regression_feature(row: dict, sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    direction = float(sign) * row["axis"]
    perpendicular = np.asarray([-direction[1], direction[0]], np.float32)
    handle, opposite = (
        (row["positive"], row["negative"])
        if sign > 0.0
        else (row["negative"], row["positive"])
    )
    scene = np.zeros(2, np.float32)
    if row["stand"] is not None:
        delta = row["stand"][:2] - row["centre"]
        scene = np.asarray([delta @ direction, delta @ perpendicular], np.float32)
    feature = np.concatenate(
        [
            handle - opposite,
            handle + opposite,
            np.asarray(
                [
                    abs(row["skew"]),
                    np.log(max(row["count"], 1)),
                    np.log(max(row["ratio"], 1.0)),
                ],
                np.float32,
            ),
            row["centre"],
            direction,
            scene,
        ]
    ).astype(np.float32)
    return feature, direction, perpendicular


def evaluate(
    rows: list[dict],
    train: list[dict],
    k_sign: int,
    k_offset: int,
) -> dict:
    sign_x = np.stack([row["sign_feature"] for row in train])
    sign_y = np.asarray([row["sign"] for row in train])
    sign_mean, sign_scale = standardizer(sign_x)
    regression_x = np.stack([row["regression_feature"] for row in train])
    regression_y = np.stack([row["local_target"] for row in train])
    regression_mean, regression_scale = standardizer(regression_x)
    details = []
    for row in rows:
        sign_distance = np.linalg.norm(
            (sign_x - row["sign_feature"][None]) / sign_scale[None], axis=1
        )
        sign_neighbors = np.argsort(sign_distance)[:k_sign]
        predicted_sign = 1.0 if float(np.sum(sign_y[sign_neighbors])) >= 0.0 else -1.0
        feature, direction, perpendicular = directed_regression_feature(
            row, predicted_sign
        )
        regression_distance = np.linalg.norm(
            (regression_x - feature[None]) / regression_scale[None], axis=1
        )
        offset_neighbors = np.argsort(regression_distance)[:k_offset]
        local = np.median(regression_y[offset_neighbors], axis=0)
        prediction = (
            row["centre"] + local[0] * direction + local[1] * perpendicular
        )
        error = float(np.linalg.norm(prediction - row["target"]))
        details.append(
            {
                "episode": row["index"],
                "sign_correct": bool(predicted_sign == row["sign"]),
                "error_mm": 1000.0 * error,
                "predicted_xy": prediction.tolist(),
                "target_xy": row["target"].tolist(),
                "sign_neighbors": [train[i]["index"] for i in sign_neighbors],
                "offset_neighbors": [train[i]["index"] for i in offset_neighbors],
            }
        )
    errors = np.asarray([item["error_mm"] for item in details])
    return {
        "k_sign": k_sign,
        "k_offset": k_offset,
        "count": len(details),
        "sign_accuracy": float(np.mean([item["sign_correct"] for item in details])),
        "mean_error_mm": float(errors.mean()),
        "median_error_mm": float(np.median(errors)),
        "p90_error_mm": float(np.quantile(errors, 0.9)),
        "within_20mm": float(np.mean(errors <= 20.0)),
        "rows": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    episode_root = args.data_root / TASK / "variation0"
    all_indices = FIT + HOLDOUT + SELECTION
    loaded = {index: load_row(episode_root, index) for index in all_indices}
    fit = [loaded[index] for index in FIT if loaded[index] is not None]
    holdout = [loaded[index] for index in HOLDOUT if loaded[index] is not None]
    selection = [loaded[index] for index in SELECTION if loaded[index] is not None]
    candidates = []
    for k_sign in (1, 3, 5, 7):
        for k_offset in (1, 3, 5, 7):
            candidates.append(
                {
                    "holdout": evaluate(holdout, fit, k_sign, k_offset),
                    "selection": evaluate(selection, fit, k_sign, k_offset),
                }
            )
    ranked = sorted(
        candidates,
        key=lambda item: (
            -item["holdout"]["sign_accuracy"],
            item["holdout"]["mean_error_mm"],
            item["holdout"]["p90_error_mm"],
            item["holdout"]["k_sign"] + item["holdout"]["k_offset"],
        ),
    )
    result = {
        "schema": "sparseroute-wam.rlbench-phase1241-put-endpoint-knn-analysis.v1",
        "fit_episode_indices": [0, 55],
        "holdout_episode_indices": [56, 63],
        "selection_episode_indices": [64, 71],
        "official_validation_used": False,
        "sealed_test_used": False,
        "omitted": [index for index in all_indices if loaded[index] is None],
        "best": ranked[0],
        "candidate_summary": [
            {
                "k_sign": item["holdout"]["k_sign"],
                "k_offset": item["holdout"]["k_offset"],
                "holdout_sign_accuracy": item["holdout"]["sign_accuracy"],
                "holdout_mean_error_mm": item["holdout"]["mean_error_mm"],
                "selection_sign_accuracy": item["selection"]["sign_accuracy"],
                "selection_mean_error_mm": item["selection"]["mean_error_mm"],
                "selection_p90_error_mm": item["selection"]["p90_error_mm"],
            }
            for item in ranked
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
