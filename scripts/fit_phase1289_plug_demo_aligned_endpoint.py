#!/usr/bin/env python3
"""Train-only CV for a demo-aligned Plug endpoint keypoint expert."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_plug_trainselect_v1/plug_charger_in_power_supply/variation0"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_phase1260_rlbench_plug_final_pose_keypoint as base  # noqa: E402
from sparseroute_wam.models.rlbench_trajectory_route import (  # noqa: E402
    plug_front_keypoint_geometry_feature,
)


XYZ_CENTER = np.asarray([0.32, 0.0, 0.90], np.float32)
XYZ_SCALE = np.asarray([0.30, 0.30, 0.20], np.float32)


def pointcloud_from_depth(
    depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray
) -> np.ndarray:
    height, width = depth.shape
    xx, yy = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1).astype(np.float64)
    camera_points = pixels * depth[..., None].astype(np.float64)
    center = extrinsics[:3, 3, None].astype(np.float64)
    rotation_inverse = extrinsics[:3, :3].astype(np.float64).T
    projection = intrinsics.astype(np.float64) @ np.concatenate(
        (rotation_inverse, -rotation_inverse @ center), axis=1
    )
    projection_h = np.concatenate(
        (projection, np.asarray([[0.0, 0.0, 0.0, 1.0]])), axis=0
    )
    inverse = np.linalg.inv(projection_h)[:3]
    homogeneous = np.concatenate(
        (camera_points, np.ones((height, width, 1), np.float64)), axis=-1
    )
    world = homogeneous.reshape(-1, 4) @ inverse.T
    return world.reshape(height, width, 3).astype(np.float32)


def quaternion_z_axis_xy(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, np.float64)
    axis = np.asarray(
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x)], np.float64
    )
    return (axis / max(float(np.linalg.norm(axis)), 1e-8)).astype(np.float32)


def load_train():
    inputs, clouds, target_uv, target_axis, target_xyz, target_quaternion = [], [], [], [], [], []
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coordinates = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(np.float32)
    reference_quaternion = None
    release_indices = []
    for episode_index in range(64):
        with np.load(DATA / f"episode{episode_index}.npz", allow_pickle=False) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            releases = np.flatnonzero(np.diff(gripper) > 0.5) + 1
            if len(releases) != 1:
                raise ValueError(f"episode{episode_index}: expected one release")
            release_index = int(releases[0])
            pose = np.asarray(episode["ee_pose"][release_index], np.float32)
            rgb = np.asarray(episode["front_rgb"][0], np.float32) / 255.0
            depth = np.asarray(episode["front_depth"][0], np.float32)
            extrinsics = np.asarray(episode["front_extrinsics"][0], np.float32)
            intrinsics = np.asarray(episode["front_intrinsics"][0], np.float32)
        cloud = pointcloud_from_depth(depth, extrinsics, intrinsics)
        normalized = (cloud - XYZ_CENTER) / XYZ_SCALE
        value = np.concatenate(
            (rgb.transpose(2, 0, 1), normalized.transpose(2, 0, 1), coordinates), 0
        )
        quaternion = pose[3:] / max(float(np.linalg.norm(pose[3:])), 1e-8)
        if reference_quaternion is None:
            reference_quaternion = quaternion.copy()
        if float(quaternion @ reference_quaternion) < 0.0:
            quaternion = -quaternion
        inputs.append(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))
        clouds.append(cloud)
        target_uv.append(base.project(pose[:3], extrinsics, intrinsics))
        target_axis.append(quaternion_z_axis_xy(quaternion))
        target_xyz.append(pose[:3])
        target_quaternion.append(quaternion)
        release_indices.append(release_index)
    return (
        np.stack(inputs), np.stack(clouds), np.stack(target_uv),
        np.stack(target_axis), np.stack(target_xyz), np.stack(target_quaternion),
        release_indices,
    )


def feature(points: np.ndarray, uv: np.ndarray, axis: np.ndarray) -> np.ndarray:
    local = plug_front_keypoint_geometry_feature(points, uv)
    if local is None:
        local = np.zeros(8, np.float32)
    return np.concatenate((base.calibration_feature(uv, axis), local)).astype(np.float32)


@torch.no_grad()
def predict(model, x: torch.Tensor):
    logits, axis = model(x.cuda())
    return base.expected_uv(logits).cpu().numpy(), axis.cpu().numpy()


def quaternion_errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    prediction = prediction / np.maximum(np.linalg.norm(prediction, axis=1, keepdims=True), 1e-8)
    target = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-8)
    dots = np.clip(np.abs(np.sum(prediction * target, axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs, clouds, uv, axis, xyz, quaternion, release_indices = load_train()
    x = torch.from_numpy(inputs)
    ids = np.arange(64)
    alphas = (1e-4, 1e-3, 1e-2, 1e-1)
    position_errors = {alpha: [] for alpha in alphas}
    orientation_errors = {alpha: [] for alpha in alphas}
    folds = []
    for fold in range(4):
        val_ids = ids[ids % 4 == fold]
        train_ids = ids[ids % 4 != fold]
        model, keypoint_metrics = base.train_fold(
            x, torch.from_numpy(uv), torch.from_numpy(axis), train_ids, val_ids,
            int(args.steps), 20261029 + fold,
        )
        predicted_uv, predicted_axis = predict(model, x)
        features = np.stack([feature(clouds[i], predicted_uv[i], predicted_axis[i]) for i in ids])
        row = {
            "fold": fold,
            "uv_mean_px": float(keypoint_metrics["uv_mean_px"]),
            "axis_mean_deg": float(keypoint_metrics["axis_mean_deg"]),
        }
        for alpha in alphas:
            position_model = base.fit_geometry(features[train_ids], xyz[train_ids], alpha)
            orientation_model = base.fit_geometry(features[train_ids], quaternion[train_ids], alpha)
            predicted_xyz = np.stack([base.apply_geometry(position_model, features[i]) for i in val_ids])
            predicted_q = np.stack([base.apply_geometry(orientation_model, features[i]) for i in val_ids])
            mm = np.linalg.norm(predicted_xyz - xyz[val_ids], axis=1) * 1000.0
            degrees = quaternion_errors(predicted_q, quaternion[val_ids])
            position_errors[alpha].extend(mm.tolist())
            orientation_errors[alpha].extend(degrees.tolist())
            row[f"alpha_{alpha:g}_xyz_mean_mm"] = float(mm.mean())
            row[f"alpha_{alpha:g}_q_mean_deg"] = float(degrees.mean())
        folds.append(row)
        print(json.dumps(row), flush=True)
    aggregate = {}
    for alpha in alphas:
        mm = np.asarray(position_errors[alpha])
        degrees = np.asarray(orientation_errors[alpha])
        aggregate[alpha] = {
            "xyz_mean_mm": float(mm.mean()),
            "xyz_median_mm": float(np.median(mm)),
            "xyz_p90_mm": float(np.percentile(mm, 90)),
            "q_mean_deg": float(degrees.mean()),
            "q_median_deg": float(np.median(degrees)),
            "q_p90_deg": float(np.percentile(degrees, 90)),
        }
    selected_alpha = min(alphas, key=lambda value: aggregate[value]["xyz_mean_mm"])
    final_model, train_metrics = base.train_fold(
        x, torch.from_numpy(uv), torch.from_numpy(axis), ids, ids,
        int(args.steps), 20261039,
    )
    predicted_uv, predicted_axis = predict(final_model, x)
    features = np.stack([feature(clouds[i], predicted_uv[i], predicted_axis[i]) for i in ids])
    geometry = base.fit_geometry(features, xyz, selected_alpha)
    orientation_geometry = base.fit_geometry(features, quaternion, selected_alpha)
    parameter_count = sum(p.numel() for p in final_model.parameters())
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-demo-aligned-endpoint.v1",
        "state_dict": final_model.cpu().state_dict(),
        "geometry": {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in geometry.items()},
        "orientation_geometry": {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in orientation_geometry.items()},
        "parameter_count": int(parameter_count),
        "geometry_feature_kind": "predicted_endpoint_pixel_axis_local_rgbd_plane",
        "selected_alpha": selected_alpha,
        "training_episode_indices": [0, 63],
        "target_semantics": "same-demo actual release observation ee_pose",
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_demo_endpoint.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-demo-aligned-endpoint-cv.v1",
        "folds": folds,
        "aggregate_by_alpha": {str(k): v for k, v in aggregate.items()},
        "selected_alpha": selected_alpha,
        "selected_metrics": aggregate[selected_alpha],
        "final_train_metrics": {
            "uv_mean_px": float(train_metrics["uv_mean_px"]),
            "axis_mean_deg": float(train_metrics["axis_mean_deg"]),
        },
        "neural_parameter_count": int(parameter_count),
        "geometry_calibration_parameters": int(sum(np.asarray(v).size for v in geometry.values())),
        "orientation_calibration_parameters": int(sum(np.asarray(v).size for v in orientation_geometry.values())),
        "release_index_range": [int(min(release_indices)), int(max(release_indices))],
        "optimization_episode_indices": [0, 63],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
