#!/usr/bin/env python3
"""Compare train-only observation-to-orientation predictors on train-heldout."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    dark_charger_measurement,
    dark_charger_patch_feature,
    initial_scene_feature,
    pointcloud_from_depth_and_camera_params,
    quaternion_angle_xyzw,
    silver_socket_measurement,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "plug_charger_in_power_supply"


def canonicalize(quaternions: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternions, np.float64).copy()
    reference = values[0]
    values[(values @ reference) < 0] *= -1
    return values


def ridge_predict(
    train_features: np.ndarray,
    train_quaternions: np.ndarray,
    query_feature: np.ndarray,
    alpha: float,
    normalize: bool = True,
) -> np.ndarray:
    x = np.asarray(train_features, np.float64)
    q = canonicalize(train_quaternions)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-4)
    x = (x - mean) / scale
    query = (np.asarray(query_feature, np.float64) - mean) / scale
    x = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    query = np.concatenate([query, np.ones(1)])
    gram = x @ x.T + alpha * np.eye(len(x))
    prediction = query @ x.T @ np.linalg.solve(gram, q)
    if normalize:
        prediction /= max(float(np.linalg.norm(prediction)), 1e-8)
    return prediction.astype(np.float32)


def episode_features(path: Path) -> tuple[
    dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray
] | None:
    with np.load(path) as episode:
        front = np.asarray(episode["front_rgb"][0], np.uint8)
        wrist = np.asarray(episode["wrist_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
        charger = dark_charger_measurement(wrist, points)
        charger_patch = dark_charger_patch_feature(wrist, points)
        socket = silver_socket_measurement(wrist, points)
        if charger is None or charger_patch is None or socket is None:
            return None
        charger_center, charger_axis = charger
        socket_center, socket_axis = socket
        global_feature = initial_scene_feature(front, wrist)
        gripper = np.asarray(episode["gripper"], np.float32)
        close = int(np.flatnonzero(gripper < 0.5)[0])
        poses = np.asarray(episode["ee_pose"], np.float32)
    base = np.concatenate(
        [charger_center, charger_axis, socket_center, socket_axis]
    ).astype(np.float32)
    features = {
        "geometry": base,
        "patch": np.concatenate([base, charger_patch]),
        "global": np.concatenate([base, global_feature]),
        "all": np.concatenate([base, charger_patch, global_feature]),
    }
    return (
        features,
        poses[close, 3:7],
        poses[-1, 3:7],
        poses[close, :3],
        poses[-1, :3],
    )


def main() -> None:
    route = RLBenchTrajectoryRoute(DATA, (TASK,), max_train_episode_index=79)
    paths = route._episode_paths(TASK)
    train_pairs = [
        (path, value)
        for path in paths
        if (value := episode_features(path)) is not None
    ]
    train_paths = [value[0] for value in train_pairs]
    train = [value[1] for value in train_pairs]
    for heldout in (80, 81):
        query_value = episode_features(
            DATA / TASK / "variation0" / f"episode{heldout}.npz"
        )
        if query_value is None:
            raise RuntimeError(f"heldout observation detection failed: {heldout}")
        query, grasp_truth, final_truth, grasp_position, final_position = query_value
        rows = []
        for feature_name in query:
            x = np.stack([value[0][feature_name] for value in train])
            for target_name, target_index, truth in (
                ("grasp", 1, grasp_truth),
                ("final", 2, final_truth),
            ):
                q = np.stack([value[target_index] for value in train])
                for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
                    prediction = ridge_predict(x, q, query[feature_name], alpha)
                    error = float(
                        np.degrees(
                            quaternion_angle_xyzw(prediction[None], truth)[0]
                        )
                    )
                    rows.append((error, feature_name, target_name, alpha))
        for target in ("grasp", "final"):
            print(
                heldout,
                target,
                sorted(value for value in rows if value[2] == target)[:10],
            )
            print(
                heldout,
                target,
                {
                    feature: round(
                        min(
                            value[0]
                            for value in rows
                            if value[1] == feature and value[2] == target
                        ),
                        2,
                    )
                    for feature in query
                },
            )
        geometry_x = np.stack([value[0]["geometry"] for value in train])
        train_grasp_q = np.stack([value[1] for value in train])
        predicted_grasp_q = ridge_predict(
            geometry_x, train_grasp_q, query["geometry"], 0.01
        )
        candidate_q_distance = np.degrees(
            quaternion_angle_xyzw(train_grasp_q, predicted_grasp_q)
        )
        print(
            heldout,
            "geometry_q_candidates",
            [
                (
                    train_paths[int(index)].name,
                    round(float(candidate_q_distance[index]), 1),
                    round(
                        float(
                            np.degrees(
                                quaternion_angle_xyzw(
                                    train_grasp_q[index : index + 1], grasp_truth
                                )[0]
                            )
                        ),
                        1,
                    ),
                )
                for index in np.argsort(candidate_q_distance)[:10]
            ],
        )
        for target_name, target_index, truth in (
            ("grasp_xyz", 3, grasp_position),
            ("final_xyz", 4, final_position),
        ):
            position_rows = []
            for feature_name in query:
                x = np.stack([value[0][feature_name] for value in train])
                y = np.stack([value[target_index] for value in train])
                for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
                    prediction = ridge_predict(
                        x, y, query[feature_name], alpha, normalize=False
                    )
                    position_rows.append(
                        (
                            1000 * float(np.linalg.norm(prediction - truth)),
                            feature_name,
                            alpha,
                        )
                    )
            print(heldout, target_name, sorted(position_rows)[:10])


if __name__ == "__main__":
    main()
