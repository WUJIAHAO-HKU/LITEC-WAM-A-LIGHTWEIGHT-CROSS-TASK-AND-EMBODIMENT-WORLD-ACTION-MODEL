#!/usr/bin/env python3
"""Fit the train-only sparse geometric endpoint router for PutUmbrella."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_phase1241_rlbench_put_endpoint_knn as analysis
from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
    umbrella_body_extent_points,
)


SIGN_NEIGHBORS = 3
ALONG_QUANTILES = (0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99, 1.0)
PERPENDICULAR_QUANTILES = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10)


def component(root: Path, index: int) -> np.ndarray | None:
    with np.load(root / f"episode{index}.npz") as episode:
        rgb = np.asarray(episode["front_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0],
            episode["front_extrinsics"][0],
            episode["front_intrinsics"][0],
        )
    return umbrella_body_extent_points(rgb, points)


def base(row: dict, cloud: np.ndarray, sign: float, qa: float, qp: float):
    direction = float(sign) * row["axis"]
    perpendicular = np.asarray([-direction[1], direction[0]], np.float32)
    relative = cloud[:, :2] - row["centre"][None]
    return np.asarray(
        [np.quantile(relative @ direction, qa), np.quantile(relative @ perpendicular, qp)],
        np.float32,
    )


def predict_sign(row: dict, features, labels, scale) -> float:
    distances = np.linalg.norm(
        (features - row["sign_feature"][None]) / scale[None], axis=1
    )
    nearest = np.argsort(distances)[:SIGN_NEIGHBORS]
    return 1.0 if float(np.sum(labels[nearest])) >= 0.0 else -1.0


def errors(rows, clouds, features, labels, scale, qa, qp, correction):
    output = []
    for row in rows:
        sign = predict_sign(row, features, labels, scale)
        direction = sign * row["axis"]
        perpendicular = np.asarray([-direction[1], direction[0]], np.float32)
        local = base(row, clouds[row["index"]], sign, qa, qp) + correction
        prediction = row["centre"] + local[0] * direction + local[1] * perpendicular
        output.append(
            {
                "episode": row["index"],
                "sign_correct": bool(sign == row["sign"]),
                "error_mm": float(1000.0 * np.linalg.norm(prediction - row["target"])),
                "predicted_xy": prediction.tolist(),
                "target_xy": row["target"].tolist(),
            }
        )
    return output


def metrics(rows):
    values = np.asarray([row["error_mm"] for row in rows])
    return {
        "count": len(rows),
        "sign_accuracy": float(np.mean([row["sign_correct"] for row in rows])),
        "mean_error_mm": float(values.mean()),
        "median_error_mm": float(np.median(values)),
        "p90_error_mm": float(np.quantile(values, 0.9)),
        "within_20mm": float(np.mean(values <= 20.0)),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root / analysis.TASK / "variation0"
    indices = analysis.FIT + analysis.HOLDOUT + analysis.SELECTION
    loaded = {index: analysis.load_row(root, index) for index in indices}
    rows = {index: row for index, row in loaded.items() if row is not None}
    clouds = {index: component(root, index) for index in rows}
    rows = {index: row for index, row in rows.items() if clouds[index] is not None}
    fit = [rows[index] for index in analysis.FIT if index in rows]
    holdout = [rows[index] for index in analysis.HOLDOUT if index in rows]
    selection = [rows[index] for index in analysis.SELECTION if index in rows]
    features = np.stack([row["sign_feature"] for row in fit]).astype(np.float32)
    labels = np.asarray([row["sign"] for row in fit], np.float32)
    scale = features.std(0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    candidates = []
    for qa in ALONG_QUANTILES:
        for qp in PERPENDICULAR_QUANTILES:
            fit_base = np.stack(
                [base(row, clouds[row["index"]], row["sign"], qa, qp) for row in fit]
            )
            fit_target = np.stack([row["local_target"] for row in fit])
            correction = np.median(fit_target - fit_base, axis=0).astype(np.float32)
            holdout_rows = errors(
                holdout, clouds, features, labels, scale, qa, qp, correction
            )
            holdout_values = np.asarray([row["error_mm"] for row in holdout_rows])
            candidates.append(
                (
                    float(holdout_values.mean()),
                    float(np.quantile(holdout_values, 0.9)),
                    qa,
                    qp,
                    correction,
                    holdout_rows,
                )
            )
    _, _, qa, qp, correction, holdout_rows = min(candidates, key=lambda item: item[:2])
    selection_rows = errors(
        selection, clouds, features, labels, scale, qa, qp, correction
    )
    args.out_root.mkdir(parents=True, exist_ok=True)
    artifact = args.out_root / "put_geometric_endpoint_adapter.npz"
    np.savez(
        artifact,
        adapter_kind=np.asarray("geometric_quantile_knn_v1"),
        endpoint_offset_m=np.asarray(analysis.ENDPOINT_OFFSET_M, np.float32),
        endpoint_radius_m=np.asarray(analysis.ENDPOINT_RADIUS_M, np.float32),
        sign_features=features,
        sign_labels=labels,
        sign_feature_scale=scale,
        sign_neighbors=np.asarray(SIGN_NEIGHBORS, np.int64),
        along_quantile=np.asarray(qa, np.float32),
        perpendicular_quantile=np.asarray(qp, np.float32),
        local_correction=correction,
        fit_episode_min=np.asarray(0, np.int64),
        fit_episode_max=np.asarray(55, np.int64),
        holdout_episode_min=np.asarray(56, np.int64),
        holdout_episode_max=np.asarray(63, np.int64),
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase1242-put-geometric-endpoint.v1",
        "fit_episode_indices": [0, 55],
        "holdout_episode_indices": [56, 63],
        "selection_episode_indices": [64, 71],
        "official_validation_used": False,
        "sealed_test_used": False,
        "shared_body_frozen": True,
        "sign_neighbors": SIGN_NEIGHBORS,
        "along_quantile": qa,
        "perpendicular_quantile": qp,
        "local_correction": correction.tolist(),
        "cached_exemplars": len(features),
        "cached_float_count": int(features.size + labels.size + scale.size + 5),
        "artifact_bytes": artifact.stat().st_size,
        "omitted_episode_indices": [index for index in indices if index not in rows],
        "holdout": metrics(holdout_rows),
        "selection_audit": metrics(selection_rows),
    }
    (args.out_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
