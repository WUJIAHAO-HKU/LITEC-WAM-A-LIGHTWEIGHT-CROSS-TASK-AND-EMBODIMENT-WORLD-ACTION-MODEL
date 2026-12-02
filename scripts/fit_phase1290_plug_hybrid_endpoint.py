#!/usr/bin/env python3
"""CV and package v2 XYZ plus demo-aligned quaternion Plug endpoint expert."""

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

import train_phase1260_rlbench_plug_final_pose_keypoint as keypoint  # noqa: E402
import fit_phase1289_plug_demo_aligned_endpoint as demo  # noqa: E402


POSITION_SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)
ORIENTATION_SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1289_rlbench_plug_demo_aligned_endpoint/plug_demo_endpoint.pt"
)


def metrics(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    inputs, clouds, uv, axis, xyz, quaternion, _ = demo.load_train()
    x = torch.from_numpy(inputs)
    ids = np.arange(64)
    position_payload = torch.load(POSITION_SOURCE, map_location="cpu")
    position_geometry = {
        key: np.asarray(value, np.float32)
        for key, value in position_payload["geometry"].items()
    }
    alphas = (1e-4, 1e-3, 1e-2)
    xyz_errors: list[float] = []
    q_errors = {alpha: [] for alpha in alphas}
    folds = []
    for fold in range(4):
        val_ids = ids[ids % 4 == fold]
        train_ids = ids[ids % 4 != fold]
        model, train_metrics = keypoint.train_fold(
            x, torch.from_numpy(uv), torch.from_numpy(axis), train_ids, val_ids,
            int(args.steps), 20261045 + fold,
        )
        predicted_uv, predicted_axis = demo.predict(model, x)
        position_features = np.stack([
            keypoint.calibration_feature(predicted_uv[i], predicted_axis[i])
            for i in ids
        ])
        orientation_features = np.stack([
            demo.feature(clouds[i], predicted_uv[i], predicted_axis[i])
            for i in ids
        ])
        predicted_xyz = np.stack([
            keypoint.apply_geometry(position_geometry, position_features[i])
            for i in val_ids
        ])
        mm = np.linalg.norm(predicted_xyz - xyz[val_ids], axis=1) * 1000.0
        xyz_errors.extend(mm.tolist())
        row = {
            "fold": fold,
            "uv_mean_px": float(train_metrics["uv_mean_px"]),
            "axis_mean_deg": float(train_metrics["axis_mean_deg"]),
            "hybrid_xyz_mean_mm": float(mm.mean()),
        }
        for alpha in alphas:
            orientation_geometry = keypoint.fit_geometry(
                orientation_features[train_ids], quaternion[train_ids], alpha
            )
            predicted_q = np.stack([
                keypoint.apply_geometry(orientation_geometry, orientation_features[i])
                for i in val_ids
            ])
            degrees = demo.quaternion_errors(predicted_q, quaternion[val_ids])
            q_errors[alpha].extend(degrees.tolist())
            row[f"alpha_{alpha:g}_q_mean_deg"] = float(degrees.mean())
        folds.append(row)
        print(json.dumps(row), flush=True)

    xyz_values = np.asarray(xyz_errors)
    q_aggregate = {
        alpha: metrics(np.asarray(values), "q_deg")
        for alpha, values in q_errors.items()
    }
    selected_alpha = min(alphas, key=lambda value: q_aggregate[value]["q_deg_mean"])
    orientation_payload = torch.load(ORIENTATION_SOURCE, map_location="cpu")
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-hybrid-endpoint.v1",
        "state_dict": orientation_payload["state_dict"],
        "geometry": position_payload["geometry"],
        "orientation_geometry": orientation_payload["orientation_geometry"],
        "parameter_count": int(orientation_payload["parameter_count"]),
        "position_geometry_source": str(POSITION_SOURCE),
        "orientation_geometry_source": str(ORIENTATION_SOURCE),
        "position_feature_kind": "predicted_pixel_axis_calibration",
        "orientation_feature_kind": "predicted_pixel_axis_local_rgbd_plane",
        "maximum_orientation_correction_rad": 0.10,
        "training_episode_indices": [0, 63],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_hybrid_endpoint.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-hybrid-endpoint-cv.v1",
        "folds": folds,
        "hybrid_xyz_metrics_mm": metrics(xyz_values, "xyz_mm"),
        "orientation_metrics_by_alpha": {str(k): v for k, v in q_aggregate.items()},
        "selected_orientation_alpha": selected_alpha,
        "selected_orientation_metrics": q_aggregate[selected_alpha],
        "neural_parameter_count": int(checkpoint["parameter_count"]),
        "optimization_episode_indices": [0, 63],
        "position_source_optimization_only": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
