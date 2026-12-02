#!/usr/bin/env python3
"""Measure train-only terminal charger geometry in the gripper frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
    quaternion_rotation_matrix_xyzw,
    silver_socket_measurement,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot/plug_charger_in_power_supply/variation0"


def dark_points_local(episode, frame: int) -> np.ndarray | None:
    rgb = np.asarray(episode["wrist_rgb"][frame], dtype=np.uint8)
    points = pointcloud_from_depth_and_camera_params(
        episode["wrist_depth"][frame],
        episode["wrist_extrinsics"][frame],
        episode["wrist_intrinsics"][frame],
    )
    pose = np.asarray(episode["ee_pose"][frame], dtype=np.float32)
    finite = np.all(np.isfinite(points), axis=-1)
    maximum = rgb.max(axis=-1)
    mask = (
        (maximum < 75)
        & finite
        & (points[..., 2] >= 0.90)
        & (points[..., 2] <= 1.05)
        & (np.linalg.norm(points - pose[:3], axis=-1) <= 0.12)
    )
    values = points[mask]
    if len(values) < 8:
        return None
    rotation = quaternion_rotation_matrix_xyzw(pose[3:7])
    return ((values - pose[:3]) @ rotation).astype(np.float32)


def geometry(values: np.ndarray) -> dict:
    center = np.median(values, axis=0)
    centered = values - center
    # Remove broad background contamination before estimating the body frame.
    distance = np.linalg.norm(centered, axis=1)
    cutoff = max(float(np.quantile(distance, 0.80)), 0.004)
    centered = centered[distance <= cutoff]
    covariance = centered.T @ centered / max(len(centered), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    # Deterministic signs make episodes directly comparable.
    for column in range(3):
        axis = eigenvectors[:, column]
        pivot = int(np.argmax(np.abs(axis)))
        if axis[pivot] < 0:
            eigenvectors[:, column] *= -1
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1
    return {
        "center_local": center.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "axes_local": eigenvectors.tolist(),
        "point_count": int(len(values)),
    }


rows = []
for index in range(64):
    path = DATA / f"episode{index}.npz"
    if not path.is_file():
        continue
    with np.load(path) as episode:
        gripper = np.asarray(episode["gripper"], dtype=np.float32)
        release = np.flatnonzero((gripper[:-1] < 0.5) & (gripper[1:] >= 0.5))
        terminal = int(release[0]) if release.size else len(gripper) - 1
        initial_points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
        socket = silver_socket_measurement(episode["wrist_rgb"][0], initial_points)
        chosen = None
        for frame in range(max(0, terminal - 5), terminal):
            values = dark_points_local(episode, frame)
            if values is not None:
                chosen = (frame, geometry(values))
        if socket is None or chosen is None:
            continue
        frame, measured = chosen
        pose = np.asarray(episode["ee_pose"][frame], dtype=np.float32)
        rotation = quaternion_rotation_matrix_xyzw(pose[3:7])
        plug_world = pose[:3] + rotation @ np.asarray(measured["center_local"], dtype=np.float32)
        measured.update(
            {
                "episode": index,
                "frame": frame,
                "terminal": terminal,
                "socket_to_plug_local": (rotation.T @ (socket[0] - plug_world)).tolist(),
            }
        )
        rows.append(measured)

axes = np.asarray([row["axes_local"] for row in rows], dtype=np.float64)
centers = np.asarray([row["center_local"] for row in rows], dtype=np.float64)
eigenvalues = np.asarray([row["eigenvalues"] for row in rows], dtype=np.float64)
reference = axes[0]
angles = np.degrees(
    np.arccos(np.clip(np.abs(np.einsum("nij,ij->nj", axes, reference)), 0.0, 1.0))
)
summary = {
    "episodes": len(rows),
    "center_local_median": np.median(centers, axis=0).tolist(),
    "center_local_mad": np.median(np.abs(centers - np.median(centers, axis=0)), axis=0).tolist(),
    "eigenvalue_median": np.median(eigenvalues, axis=0).tolist(),
    "axis_angle_to_episode0_median_deg": np.median(angles, axis=0).tolist(),
    "axis_angle_to_episode0_p90_deg": np.quantile(angles, 0.90, axis=0).tolist(),
    "rows": rows,
}
print(json.dumps(summary, indent=2))
