#!/usr/bin/env python3
"""Learn a tiny train-only RGB-D component ranker for PutUmbrella grasping."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    _binary_components,
    pointcloud_from_depth_and_camera_params,
    umbrella_stand_top_measurement,
)


TASK = "put_umbrella_in_umbrella_stand"
TRAIN = tuple(range(64))
SELECTION = tuple(range(64, 72))


def target(episode) -> np.ndarray:
    gripper = np.asarray(episode["gripper"], np.float32)
    transition = np.flatnonzero((gripper[:-1] >= 0.5) & (gripper[1:] < 0.5))
    return np.asarray(episode["ee_pose"][int(transition[0] + 1), :3], np.float32)


def candidates(rgb: np.ndarray, points: np.ndarray) -> list[dict]:
    rgb = np.asarray(rgb, np.uint8)
    points = np.asarray(points, np.float32)
    red, green, blue = [rgb[..., i].astype(np.int16) for i in range(3)]
    yy = np.indices(red.shape)[0]
    mask = (
        (red >= 22) & (red <= 140)
        & (red >= green + 2) & (red >= blue + 3)
        & (green <= 130) & (blue <= 125)
        & (yy >= int(0.28 * rgb.shape[0]))
        & np.all(np.isfinite(points), axis=-1)
        & (points[..., 2] >= 0.90) & (points[..., 2] <= 1.06)
    )
    stand = umbrella_stand_top_measurement(rgb, points)
    output = []
    for component in _binary_components(mask):
        if not 1 <= len(component) <= 240:
            continue
        ys = component[:, 0].astype(np.float32)
        xs = component[:, 1].astype(np.float32)
        width = float(xs.max() - xs.min() + 1)
        height = float(ys.max() - ys.min() + 1)
        if width > 24 or height > 30:
            continue
        colours = rgb[component[:, 0], component[:, 1]].astype(np.float32)
        world = points[component[:, 0], component[:, 1]]
        centre = np.median(world, axis=0).astype(np.float32)
        centred = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1)
        covariance = centred.T @ centred / max(len(component) - 1, 1)
        eigenvalues = np.linalg.eigvalsh(covariance)
        elongation = float((eigenvalues[-1] + 0.2) / (eigenvalues[0] + 0.2))
        stand_distance = (
            0.5 if stand is None
            else float(np.linalg.norm(centre[:2] - stand[:2]))
        )
        mean = colours.mean(0)
        std = colours.std(0)
        feature = np.asarray([
            np.log1p(len(component)), width, height, width / max(height, 1.0),
            elongation, *mean.tolist(), *std.tolist(),
            mean[0] - mean[1], mean[0] - mean[2],
            float(xs.mean() / rgb.shape[1]), float(ys.mean() / rgb.shape[0]),
            float(centre[2]), float(np.ptp(world[:, 2])), stand_distance,
        ], np.float64)
        output.append({"centre": centre, "feature": feature, "size": len(component)})
    return output


def load(root: Path, indices: tuple[int, ...]) -> list[dict]:
    rows = []
    for index in indices:
        with np.load(root / f"episode{index}.npz") as episode:
            rgb = episode["front_rgb"][0]
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            goal = target(episode)
        options = candidates(rgb, points)
        if not options:
            rows.append({"index": index, "target": goal, "candidates": [], "positive": None})
            continue
        distances = [float(np.linalg.norm(item["centre"][:2] - goal[:2])) for item in options]
        positive = int(np.argmin(distances))
        rows.append({"index": index, "target": goal, "candidates": options, "positive": positive})
    return rows


def fit_standardizer(train_rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack([item["feature"] for row in train_rows for item in row["candidates"]])
    mean, scale = values.mean(0), values.std(0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def design(rows: list[dict], mean: np.ndarray, scale: np.ndarray):
    x, y, weights = [], [], []
    for row in rows:
        count = len(row["candidates"])
        for candidate_index, item in enumerate(row["candidates"]):
            x.append(np.r_[1.0, (item["feature"] - mean) / scale])
            positive = candidate_index == row["positive"]
            y.append(float(positive))
            weights.append(0.5 if positive else 0.5 / max(count - 1, 1))
    return np.stack(x), np.asarray(y), np.asarray(weights)


def ridge(x: np.ndarray, y: np.ndarray, alpha: float, weights=None) -> np.ndarray:
    if weights is None:
        weights = np.ones(len(x))
    root = np.sqrt(weights)[:, None]
    regularizer = float(alpha) * np.eye(x.shape[1])
    regularizer[0, 0] = 0.0
    return np.linalg.solve((x * root).T @ (x * root) + regularizer, (x * root).T @ (y * root[:, 0]))


def evaluate(rows, mean, scale, classifier, correction) -> dict:
    errors, oracle, selected_indices = [], [], []
    for row in rows:
        if not row["candidates"]:
            errors.append(float("inf")); oracle.append(float("inf")); selected_indices.append(None); continue
        x = np.stack([np.r_[1.0, (item["feature"] - mean) / scale] for item in row["candidates"]])
        chosen = int(np.argmax(x @ classifier))
        centre = row["candidates"][chosen]["centre"]
        prediction = centre[:2] + x[chosen] @ correction
        errors.append(float(np.linalg.norm(prediction - row["target"][:2])))
        oracle.append(min(float(np.linalg.norm(item["centre"][:2] - row["target"][:2])) for item in row["candidates"]))
        selected_indices.append(chosen)
    finite = np.asarray([value for value in errors if np.isfinite(value)])
    return {
        "mean_xy_m": float(finite.mean()), "median_xy_m": float(np.median(finite)),
        "p90_xy_m": float(np.quantile(finite, 0.9)), "maximum_xy_m": float(finite.max()),
        "missing": int(sum(not np.isfinite(value) for value in errors)),
        "oracle_mean_component_centre_xy_m": float(np.mean(oracle)),
        "errors_m": errors, "selected_component_indices": selected_indices,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / TASK / "variation0"
    train_rows, selection_rows = load(root, TRAIN), load(root, SELECTION)
    mean, scale = fit_standardizer(train_rows)
    train_x, train_label, weights = design(train_rows, mean, scale)
    positive_x, correction_y = [], []
    for row in train_rows:
        if row["positive"] is None:
            continue
        item = row["candidates"][row["positive"]]
        positive_x.append(np.r_[1.0, (item["feature"] - mean) / scale])
        correction_y.append(row["target"][:2] - item["centre"][:2])
    positive_x, correction_y = np.stack(positive_x), np.stack(correction_y)
    trials = []
    for classifier_alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        classifier = ridge(train_x, train_label, classifier_alpha, weights)
        for correction_alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
            correction = np.stack([
                ridge(positive_x, correction_y[:, dim], correction_alpha)
                for dim in range(2)
            ], axis=1)
            result = evaluate(selection_rows, mean, scale, classifier, correction)
            trials.append({
                "classifier_alpha": classifier_alpha,
                "correction_alpha": correction_alpha,
                **result,
            })
    trials.sort(key=lambda row: (row["missing"], row["p90_xy_m"], row["mean_xy_m"]))
    result = {
        "schema": "sparseroute-wam.rlbench-phase796-put-component-selection.v1",
        "optimization_episode_indices": [0, 63], "selection_episode_indices": [64, 71],
        "development_episode_indices_loaded": False,
        "official_validation_used": False, "sealed_test_used": False,
        "train_episode_count": len(train_rows),
        "train_candidate_count": int(sum(len(row["candidates"]) for row in train_rows)),
        "best": trials[0], "top10": trials[:10],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
