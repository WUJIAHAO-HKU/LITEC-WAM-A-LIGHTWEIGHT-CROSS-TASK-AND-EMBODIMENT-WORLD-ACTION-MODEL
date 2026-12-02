#!/usr/bin/env python3
"""Train-only CV for fusing keypoint, axis, and local RGB-D plane geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_phase1260_rlbench_plug_final_pose_keypoint as base  # noqa: E402
from sparseroute_wam.models.rlbench_trajectory_route import (  # noqa: E402
    plug_front_keypoint_geometry_feature,
)


SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)
XYZ_CENTER = np.asarray([0.32, 0.0, 0.90], np.float32)
XYZ_SCALE = np.asarray([0.30, 0.30, 0.20], np.float32)


def point_clouds(inputs: np.ndarray) -> np.ndarray:
    normalized = inputs[:, 3:6].transpose(0, 2, 3, 1)
    return normalized * XYZ_SCALE[None, None, None] + XYZ_CENTER[None, None, None]


def fusion_feature(points: np.ndarray, uv: np.ndarray, axis: np.ndarray) -> np.ndarray:
    calibration = base.calibration_feature(uv, axis)
    local = plug_front_keypoint_geometry_feature(points, uv)
    if local is None:
        local = np.zeros(8, np.float32)
    return np.concatenate((calibration, local)).astype(np.float32)


@torch.no_grad()
def predict(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    logits, axis = model(x.cuda())
    return base.expected_uv(logits).cpu().numpy(), axis.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    inputs, target_uv, target_axis, target_xyz = base.load_train()
    x = torch.from_numpy(inputs)
    clouds = point_clouds(inputs)
    ids = np.arange(64)
    alphas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    errors_by_alpha = {alpha: [] for alpha in alphas}
    fold_rows = []
    for fold in range(4):
        val_ids = ids[ids % 4 == fold]
        train_ids = ids[ids % 4 != fold]
        model, keypoint_metrics = base.train_fold(
            x,
            torch.from_numpy(target_uv),
            torch.from_numpy(target_axis),
            train_ids,
            val_ids,
            int(args.steps),
            20261021 + fold,
        )
        predicted_uv, predicted_axis = predict(model, x)
        all_features = np.stack([
            fusion_feature(clouds[index], predicted_uv[index], predicted_axis[index])
            for index in ids
        ])
        row = {"fold": fold}
        for alpha in alphas:
            geometry = base.fit_geometry(
                all_features[train_ids], target_xyz[train_ids], alpha=alpha
            )
            prediction = np.stack([
                base.apply_geometry(geometry, all_features[index]) for index in val_ids
            ])
            error = np.linalg.norm(prediction - target_xyz[val_ids], axis=1) * 1000.0
            errors_by_alpha[alpha].extend(error.tolist())
            row[f"alpha_{alpha:g}_mean_mm"] = float(error.mean())
        row["uv_mean_px"] = keypoint_metrics["uv_mean_px"]
        row["axis_mean_deg"] = keypoint_metrics["axis_mean_deg"]
        fold_rows.append(row)
        print(json.dumps(row), flush=True)

    aggregate = {
        alpha: {
            "mean_mm": float(np.mean(values)),
            "median_mm": float(np.median(values)),
            "p90_mm": float(np.percentile(values, 90)),
        }
        for alpha, values in errors_by_alpha.items()
    }
    selected_alpha = min(alphas, key=lambda alpha: aggregate[alpha]["mean_mm"])

    checkpoint = torch.load(SOURCE, map_location="cpu")
    model = base.TinyKeypointUNet().cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    predicted_uv, predicted_axis = predict(model, x)
    all_features = np.stack([
        fusion_feature(clouds[index], predicted_uv[index], predicted_axis[index])
        for index in ids
    ])
    geometry = base.fit_geometry(all_features, target_xyz, alpha=selected_alpha)
    checkpoint["schema"] = "sparseroute-wam.rlbench-plug-front-keypoint.v4"
    checkpoint["geometry"] = {
        key: torch.from_numpy(np.asarray(value, np.float32))
        for key, value in geometry.items()
    }
    checkpoint["geometry_feature_kind"] = "keypoint_axis_local_rgbd_plane"
    checkpoint["selected_geometry_alpha"] = selected_alpha
    checkpoint["training_supervision"] = list(checkpoint["training_supervision"]) + [
        "local_rgbd_surface_and_normal"
    ]
    torch.save(checkpoint, args.out / "plug_front_keypoint.pt")

    summary = {
        "schema": "sparseroute-wam.rlbench-plug-keypoint-rgbd-fusion-cv.v1",
        "folds": fold_rows,
        "aggregate_by_alpha": {str(key): value for key, value in aggregate.items()},
        "selected_alpha": selected_alpha,
        "selected_metrics": aggregate[selected_alpha],
        "neural_parameter_count": int(checkpoint["parameter_count"]),
        "geometry_calibration_parameters": int(
            sum(np.asarray(value).size for value in geometry.values())
        ),
        "optimization_episode_indices": [0, 63],
        "inference_inputs": ["front_rgb", "front_point_cloud"],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
