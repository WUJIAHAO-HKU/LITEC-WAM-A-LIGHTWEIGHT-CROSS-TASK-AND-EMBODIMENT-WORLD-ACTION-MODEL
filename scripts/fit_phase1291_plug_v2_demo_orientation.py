#!/usr/bin/env python3
"""Fit a demo-aligned quaternion calibration on the frozen v2 Plug expert."""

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


SOURCE = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_deg": float(values.mean()),
        "median_deg": float(np.median(values)),
        "p90_deg": float(np.percentile(values, 90)),
        "max_deg": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    inputs, clouds, _, _, _, quaternion, _ = demo.load_train()
    x = torch.from_numpy(inputs)
    source = torch.load(SOURCE, map_location="cpu")
    model = keypoint.TinyKeypointUNet().cuda().eval()
    model.load_state_dict(source["state_dict"])
    predicted_uv, predicted_axis = demo.predict(model, x)
    feature_sets = {
        "predicted_pixel_axis_calibration": np.stack([
            keypoint.calibration_feature(predicted_uv[i], predicted_axis[i])
            for i in range(64)
        ]),
        "predicted_pixel_axis_local_rgbd_plane": np.stack([
            demo.feature(clouds[i], predicted_uv[i], predicted_axis[i])
            for i in range(64)
        ]),
    }
    ids = np.arange(64)
    alphas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    candidates = {}
    for feature_kind, features in feature_sets.items():
        for alpha in alphas:
            errors = []
            fold_means = []
            for fold in range(4):
                val_ids = ids[ids % 4 == fold]
                train_ids = ids[ids % 4 != fold]
                geometry = keypoint.fit_geometry(
                    features[train_ids], quaternion[train_ids], alpha
                )
                prediction = np.stack([
                    keypoint.apply_geometry(geometry, features[i]) for i in val_ids
                ])
                degrees = demo.quaternion_errors(prediction, quaternion[val_ids])
                errors.extend(degrees.tolist())
                fold_means.append(float(degrees.mean()))
            key = f"{feature_kind}|alpha={alpha:g}"
            candidates[key] = {
                "feature_kind": feature_kind,
                "alpha": alpha,
                "fold_mean_deg": fold_means,
                **summarize(np.asarray(errors)),
            }
    selected_key = min(candidates, key=lambda key: candidates[key]["mean_deg"])
    selected = candidates[selected_key]
    features = feature_sets[selected["feature_kind"]]
    orientation_geometry = keypoint.fit_geometry(
        features, quaternion, float(selected["alpha"])
    )
    checkpoint = dict(source)
    checkpoint["schema"] = "sparseroute-wam.rlbench-plug-front-keypoint.v5"
    checkpoint["orientation_geometry"] = {
        key: torch.from_numpy(np.asarray(value, np.float32))
        for key, value in orientation_geometry.items()
    }
    checkpoint["orientation_feature_kind"] = selected["feature_kind"]
    checkpoint["maximum_orientation_correction_rad"] = 0.10
    checkpoint["orientation_training_episode_indices"] = [0, 63]
    checkpoint["orientation_target_semantics"] = "same-demo actual release ee quaternion"
    checkpoint["policy_privileged_state_used"] = False
    checkpoint["official_validation_used"] = False
    checkpoint["sealed_test_used"] = False
    torch.save(checkpoint, args.out / "plug_v2_demo_orientation.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-v2-demo-orientation-cv.v1",
        "position_network_and_geometry_unchanged_from": str(SOURCE),
        "position_output_invariance_by_construction": True,
        "candidates": candidates,
        "selected": selected,
        "neural_parameter_count": int(source["parameter_count"]),
        "orientation_calibration_parameters": int(
            sum(np.asarray(value).size for value in orientation_geometry.values())
        ),
        "optimization_episode_indices": [0, 63],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
