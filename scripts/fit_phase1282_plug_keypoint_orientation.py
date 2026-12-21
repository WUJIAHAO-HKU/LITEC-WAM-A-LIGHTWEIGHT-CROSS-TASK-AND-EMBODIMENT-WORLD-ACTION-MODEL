#!/usr/bin/env python3
"""Fit train-only quaternion calibration on the existing Plug keypoint head."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import train_phase1260_rlbench_plug_final_pose_keypoint as base  # noqa: E402


GEOMETRY_ROOT = Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1259_rlbench_plug_insertion_geometry"
)
SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)


def load_quaternions() -> np.ndarray:
    values = []
    for episode_index in range(64):
        with np.load(GEOMETRY_ROOT / f"episode{episode_index}.npz", allow_pickle=False) as episode:
            if bool(episode["policy_privileged_state_used"]):
                raise ValueError("collector reports privileged policy input")
            values.append(np.asarray(episode["final_insertion_waypoint_pose"][3:7], np.float32))
    quaternions = np.stack(values)
    quaternions /= np.maximum(np.linalg.norm(quaternions, axis=1, keepdims=True), 1e-8)
    reference = quaternions[0]
    quaternions[quaternions @ reference < 0.0] *= -1.0
    return quaternions


def normalize_quaternion(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, np.float64)
    return value / max(float(np.linalg.norm(value)), 1e-8)


def angular_error_deg(prediction: np.ndarray, target: np.ndarray) -> float:
    dot = abs(float(normalize_quaternion(prediction) @ normalize_quaternion(target)))
    return float(np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    inputs, target_uv, target_axis, target_xyz = base.load_train()
    target_q = load_quaternions()
    x = torch.from_numpy(inputs)
    uv = torch.from_numpy(target_uv)
    axis = torch.from_numpy(target_axis)
    fold_rows = []
    endpoint_errors = []
    orientation_errors = []
    ids = np.arange(64)
    for fold in range(4):
        val_ids = ids[ids % 4 == fold]
        train_ids = ids[ids % 4 != fold]
        _, metrics = base.train_fold(
            x, uv, axis, train_ids, val_ids, int(args.steps), 20261011 + fold
        )
        predicted_uv = metrics.pop("prediction")
        predicted_axis = metrics.pop("predicted_axis")
        train_features = np.stack([
            base.calibration_feature(target_uv[index], target_axis[index])
            for index in train_ids
        ])
        xyz_geometry = base.fit_geometry(train_features, target_xyz[train_ids])
        q_geometry = base.fit_geometry(train_features, target_q[train_ids], alpha=1e-3)
        predicted_features = np.stack([
            base.calibration_feature(pixel, direction)
            for pixel, direction in zip(predicted_uv, predicted_axis)
        ])
        predicted_xyz = np.stack([
            base.apply_geometry(xyz_geometry, feature) for feature in predicted_features
        ])
        predicted_q = np.stack([
            normalize_quaternion(base.apply_geometry(q_geometry, feature))
            for feature in predicted_features
        ])
        xyz_error = np.linalg.norm(predicted_xyz - target_xyz[val_ids], axis=1) * 1000.0
        q_error = np.asarray([
            angular_error_deg(prediction, target)
            for prediction, target in zip(predicted_q, target_q[val_ids])
        ])
        endpoint_errors.extend(xyz_error.tolist())
        orientation_errors.extend(q_error.tolist())
        row = {
            "fold": fold,
            "uv_mean_px": metrics["uv_mean_px"],
            "axis_mean_deg": metrics["axis_mean_deg"],
            "endpoint_mean_mm": float(xyz_error.mean()),
            "orientation_mean_deg": float(q_error.mean()),
            "orientation_median_deg": float(np.median(q_error)),
        }
        fold_rows.append(row)
        print(json.dumps(row), flush=True)

    all_features = np.stack([
        base.calibration_feature(target_uv[index], target_axis[index]) for index in ids
    ])
    orientation_geometry = base.fit_geometry(all_features, target_q, alpha=1e-3)
    checkpoint = torch.load(SOURCE, map_location="cpu")
    if checkpoint.get("schema") != "sparseroute-wam.rlbench-plug-front-keypoint.v2":
        raise ValueError("unexpected source checkpoint schema")
    checkpoint["schema"] = "sparseroute-wam.rlbench-plug-front-keypoint.v3"
    checkpoint["orientation_geometry"] = {
        key: torch.from_numpy(np.asarray(value, np.float32))
        for key, value in orientation_geometry.items()
    }
    checkpoint["maximum_orientation_correction_rad"] = 0.35
    checkpoint["training_supervision"] = list(checkpoint["training_supervision"]) + [
        "final_insertion_waypoint_quaternion"
    ]
    torch.save(checkpoint, args.out / "plug_front_keypoint.pt")

    xyz_values = np.asarray(endpoint_errors)
    q_values = np.asarray(orientation_errors)
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-keypoint-orientation-cv.v1",
        "source_checkpoint": str(SOURCE),
        "folds": fold_rows,
        "endpoint_mean_mm": float(xyz_values.mean()),
        "endpoint_p90_mm": float(np.percentile(xyz_values, 90)),
        "orientation_mean_deg": float(q_values.mean()),
        "orientation_median_deg": float(np.median(q_values)),
        "orientation_p90_deg": float(np.percentile(q_values, 90)),
        "neural_parameter_count": int(checkpoint["parameter_count"]),
        "orientation_calibration_parameters": int(
            sum(np.asarray(value).size for value in orientation_geometry.values())
        ),
        "optimization_episode_indices": [0, 63],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
