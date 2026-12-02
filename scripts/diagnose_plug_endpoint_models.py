#!/usr/bin/env python3
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    dark_charger_measurement,
    dark_charger_patch_feature,
    pointcloud_from_depth_and_camera_params,
    quaternion_angle_xyzw,
    ridge_observation_prediction,
    silver_socket_measurement,
)


ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/data/rlbench_mt15_rgbd_pilot/"
    "plug_charger_in_power_supply/variation0"
)


@lru_cache(maxsize=None)
def load(index: int):
    path = ROOT / f"episode{index}.npz"
    with np.load(path) as episode:
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
        charger = dark_charger_measurement(episode["wrist_rgb"][0], points)
        socket = silver_socket_measurement(episode["wrist_rgb"][0], points)
        gripper = np.asarray(episode["gripper"], np.float32)
        release = np.flatnonzero((gripper[:-1] < 0.5) & (gripper[1:] >= 0.5))
        insertion = int(release[0]) if release.size else len(gripper) - 1
        pose = np.asarray(episode["ee_pose"][insertion], np.float32)
    if charger is None or socket is None:
        return None
    return np.concatenate([*charger, *socket]), pose[:3], pose[3:7]


@lru_cache(maxsize=None)
def load_grasp(index: int):
    path = ROOT / f"episode{index}.npz"
    with np.load(path) as episode:
        gripper = np.asarray(episode["gripper"], np.float32)
        close = np.flatnonzero(gripper < 0.5)
        if not close.size:
            return None
        return np.asarray(episode["ee_pose"][int(close[0]), 3:7], np.float32)


@lru_cache(maxsize=None)
def load_patch(index: int):
    path = ROOT / f"episode{index}.npz"
    with np.load(path) as episode:
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
        return dark_charger_patch_feature(episode["wrist_rgb"][0], points)


@lru_cache(maxsize=None)
def load_world_axis(index: int):
    path = ROOT / f"episode{index}.npz"
    with np.load(path) as episode:
        rgb = np.asarray(episode["wrist_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
    mask = (
        (rgb.max(axis=-1) < 75)
        & np.all(np.isfinite(points), axis=-1)
        & (points[..., 2] >= 0.70)
        & (points[..., 2] <= 0.90)
    )
    values = points[mask]
    if len(values) < 3:
        return None
    xy = values[:, :2] - values[:, :2].mean(axis=0, keepdims=True)
    _, vectors = np.linalg.eigh(xy.T @ xy)
    axis = vectors[:, -1]
    projections = xy @ axis
    skew = float(np.mean(projections ** 3))
    if skew < 0:
        axis = -axis
    return axis.astype(np.float32), abs(skew)


def knn(train_x, train_y, query, k: int, quaternion: bool):
    mean = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), 1e-4)
    distance = np.linalg.norm((train_x - query[None]) / scale[None], axis=1)
    selected = np.argsort(distance)[:k]
    weights = 1.0 / np.maximum(distance[selected], 0.05)
    targets = train_y[selected].copy()
    if quaternion:
        reference = targets[0]
        targets[(targets @ reference) < 0] *= -1
    prediction = np.average(targets, axis=0, weights=weights)
    if quaternion:
        prediction /= max(float(np.linalg.norm(prediction)), 1e-8)
    return prediction


def summarize(name, pos, angle):
    pos = np.asarray(pos) * 1000.0
    angle = np.asarray(angle) * 180.0 / math.pi
    print(
        f"{name:24s} xyz_mean={pos.mean():6.2f} xyz_p90={np.percentile(pos,90):6.2f} "
        f"q_mean={angle.mean():6.2f} q_p90={np.percentile(angle,90):6.2f}"
    )


def evaluate(indices, label):
    rows = [(index, load(index)) for index in indices]
    rows = [(index, row) for index, row in rows if row is not None]
    source = [(index, load(index)) for index in range(80)]
    source = [(index, row) for index, row in source if row is not None]
    print(f"{label}: eval={len(rows)} train={len(source)}")
    subsets = {"full": slice(0, 10), "socket": slice(5, 10), "socket_xyz": slice(5, 8)}
    for subset_name, subset in subsets.items():
        for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            pos_error, angle_error = [], []
            for eval_index, (query_x, query_xyz, query_q) in rows:
                training = [row for index, row in source if index != eval_index]
                train_x = np.stack([row[0][subset] for row in training])
                train_xyz = np.stack([row[1] for row in training])
                train_q = np.stack([row[2] for row in training])
                pred_xyz = ridge_observation_prediction(
                    train_x, train_xyz, query_x[subset], alpha=alpha
                )
                pred_q = ridge_observation_prediction(
                    train_x, train_q, query_x[subset], alpha=alpha, normalize_output=True
                )
                pos_error.append(np.linalg.norm(pred_xyz - query_xyz))
                angle_error.append(quaternion_angle_xyzw(pred_q[None], query_q)[0])
            summarize(f"ridge {subset_name} a={alpha:g}", pos_error, angle_error)
        for k in (1, 2, 4, 8, 16):
            pos_error, angle_error = [], []
            for eval_index, (query_x, query_xyz, query_q) in rows:
                training = [row for index, row in source if index != eval_index]
                train_x = np.stack([row[0][subset] for row in training])
                train_xyz = np.stack([row[1] for row in training])
                train_q = np.stack([row[2] for row in training])
                pred_xyz = knn(train_x, train_xyz, query_x[subset], k, False)
                pred_q = knn(train_x, train_q, query_x[subset], k, True)
                pos_error.append(np.linalg.norm(pred_xyz - query_xyz))
                angle_error.append(quaternion_angle_xyzw(pred_q[None], query_q)[0])
            summarize(f"knn {subset_name} k={k}", pos_error, angle_error)


if __name__ == "__main__":
    evaluate(range(80), "train LOO")
    evaluate(range(80, 90), "train-heldout diagnostic")
    training = [load(index) for index in range(80)]
    training = [row for row in training if row is not None]
    train_x = np.stack([row[0] for row in training])
    train_xyz = np.stack([row[1] for row in training])
    train_q = np.stack([row[2] for row in training])
    print("train-heldout full-ridge residuals: target - prediction")
    for index in range(80, 90):
        row = load(index)
        if row is None:
            continue
        query_x, query_xyz, query_q = row
        pred_xyz = ridge_observation_prediction(train_x, train_xyz, query_x, alpha=0.01)
        pred_q = ridge_observation_prediction(
            train_x, train_q, query_x, alpha=0.01, normalize_output=True
        )
        residual_mm = (query_xyz - pred_xyz) * 1000.0
        angle_deg = float(quaternion_angle_xyzw(pred_q[None], query_q)[0]) * 180 / math.pi
        print(index, np.round(residual_mm, 2).tolist(), round(angle_deg, 2))

    print("train-heldout matched-route socket-frame transfer")
    route = RLBenchTrajectoryRoute(
        ROOT.parent.parent,
        ("plug_charger_in_power_supply",),
        max_train_episode_index=79,
    )
    for index in range(80, 90):
        path = ROOT / f"episode{index}.npz"
        with np.load(path) as episode:
            front_points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0],
                episode["wrist_extrinsics"][0],
                episode["wrist_intrinsics"][0],
            )
            selected = route.select(
                "plug_charger_in_power_supply",
                episode["front_rgb"][0],
                episode["wrist_rgb"][0],
                front_points,
                wrist_points,
            )
        matched_index = int(selected.path.stem.replace("episode", ""))
        query = load(index)
        matched = load(matched_index)
        if query is None or matched is None:
            continue
        query_x, query_xyz, query_q = query
        matched_x, matched_xyz, matched_q = matched
        transfer_xyz = query_x[5:8] + (matched_xyz - matched_x[5:8])
        residual_mm = (query_xyz - transfer_xyz) * 1000.0
        angle_deg = float(
            quaternion_angle_xyzw(matched_q[None], query_q)[0]
        ) * 180 / math.pi
        grasp_angle_deg = float(
            quaternion_angle_xyzw(
                load_grasp(matched_index)[None], load_grasp(index)
            )[0]
        ) * 180 / math.pi
        axis_distance = float(np.linalg.norm(query_x[3:5] - matched_x[3:5]))
        route_training = [
            load(j) for j in range(80) if j != matched_index and load(j) is not None
        ]
        route_x = np.stack([row[0] for row in route_training])
        route_xyz = np.stack([row[1] for row in route_training])
        route_q = np.stack([row[2] for row in route_training])
        matched_pred_xyz = ridge_observation_prediction(
            route_x, route_xyz, matched_x, alpha=0.01
        )
        matched_pred_q = ridge_observation_prediction(
            route_x, route_q, matched_x, alpha=0.01, normalize_output=True
        )
        query_pred_xyz = ridge_observation_prediction(
            train_x, train_xyz, query_x, alpha=0.01
        )
        query_pred_q = ridge_observation_prediction(
            train_x, train_q, query_x, alpha=0.01, normalize_output=True
        )
        carry_xyz = query_pred_xyz + (matched_xyz - matched_pred_xyz)
        carry_residual_mm = (query_xyz - carry_xyz) * 1000.0
        left_correction = Rotation.from_quat(matched_q) * Rotation.from_quat(matched_pred_q).inv()
        left_q = (left_correction * Rotation.from_quat(query_pred_q)).as_quat()
        right_correction = Rotation.from_quat(matched_pred_q).inv() * Rotation.from_quat(matched_q)
        right_q = (Rotation.from_quat(query_pred_q) * right_correction).as_quat()
        left_error = float(quaternion_angle_xyzw(left_q[None], query_q)[0]) * 180 / math.pi
        right_error = float(quaternion_angle_xyzw(right_q[None], query_q)[0]) * 180 / math.pi
        print(
            index,
            matched_index,
            np.round(residual_mm, 2).tolist(),
            round(angle_deg, 2),
            "grasp_q", round(grasp_angle_deg, 2),
            "axis", round(axis_distance, 3),
            "carry", np.round(carry_residual_mm, 2).tolist(),
            round(left_error, 2), round(right_error, 2),
        )

    print("grasp quaternion observation regression")
    for subset_name, subset in {"full": slice(0, 10), "charger": slice(0, 5)}.items():
        for label, indices in (("train_loo", range(80)), ("trainheldout", range(80, 90))):
            errors = []
            for index in indices:
                query = load(index)
                query_q = load_grasp(index)
                if query is None or query_q is None:
                    continue
                training = [
                    (load(j), load_grasp(j))
                    for j in range(80)
                    if j != index
                ]
                training = [row for row in training if row[0] is not None and row[1] is not None]
                train_x = np.stack([row[0][0][subset] for row in training])
                train_q = np.stack([row[1] for row in training])
                pred_q = ridge_observation_prediction(
                    train_x, train_q, query[0][subset], alpha=0.01, normalize_output=True
                )
                errors.append(float(quaternion_angle_xyzw(pred_q[None], query_q)[0]))
            degrees = np.asarray(errors) * 180 / math.pi
            print(
                subset_name,
                label,
                "mean=", round(float(degrees.mean()), 2),
                "p90=", round(float(np.percentile(degrees, 90)), 2),
                "max=", round(float(degrees.max()), 2),
            )
    print("grasp quaternion patch-nearest")
    for label, indices in (("train_loo", range(80)), ("trainheldout", range(80, 90))):
        errors = []
        for index in indices:
            query_patch = load_patch(index)
            query_q = load_grasp(index)
            if query_patch is None or query_q is None:
                continue
            candidates = [
                j for j in range(80)
                if j != index and load_patch(j) is not None and load_grasp(j) is not None
            ]
            features = np.stack([load_patch(j) for j in candidates])
            nearest = candidates[int(np.argmax(features @ query_patch))]
            errors.append(
                float(quaternion_angle_xyzw(load_grasp(nearest)[None], query_q)[0])
            )
        degrees = np.asarray(errors) * 180 / math.pi
        print(
            label,
            "mean=", round(float(degrees.mean()), 2),
            "p90=", round(float(np.percentile(degrees, 90)), 2),
            "max=", round(float(degrees.max()), 2),
        )
    print("grasp quaternion world-PCA-directed-nearest")
    for label, indices in (("train_loo", range(80)), ("trainheldout", range(80, 90))):
        errors = []
        for index in indices:
            query = load_world_axis(index)
            query_q = load_grasp(index)
            if query is None or query_q is None:
                continue
            candidates = [
                j for j in range(80)
                if j != index and load_world_axis(j) is not None and load_grasp(j) is not None
            ]
            axes = np.stack([load_world_axis(j)[0] for j in candidates])
            nearest = candidates[int(np.argmin(np.linalg.norm(axes - query[0][None], axis=1)))]
            errors.append(float(quaternion_angle_xyzw(load_grasp(nearest)[None], query_q)[0]))
        degrees = np.asarray(errors) * 180 / math.pi
        print(label, "mean=", round(float(degrees.mean()), 2), "p90=", round(float(np.percentile(degrees,90)), 2), "max=", round(float(degrees.max()), 2))
