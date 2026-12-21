#!/usr/bin/env python3
"""Train-heldout-only diagnostic for observation-routed charger trajectories."""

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


def main() -> None:
    route = RLBenchTrajectoryRoute(DATA, (TASK,), max_train_episode_index=79)
    for episode_index in range(80, 90):
        query_path = DATA / TASK / "variation0" / f"episode{episode_index}.npz"
        with np.load(query_path) as episode:
            front_rgb = np.asarray(episode["front_rgb"][0], np.uint8)
            wrist_rgb = np.asarray(episode["wrist_rgb"][0], np.uint8)
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0],
                episode["wrist_extrinsics"][0],
                episode["wrist_intrinsics"][0],
            )
            front_points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            selected = route.select(
                TASK,
                front_rgb,
                wrist_rgb,
                front_points,
                wrist_points,
            )
            gripper = np.asarray(episode["gripper"], np.float32)
            close = np.flatnonzero(gripper < 0.5)
            truth_alignment = int(close[0])
            truth_release = np.flatnonzero(
                (gripper[:-1] < 0.5) & (gripper[1:] >= 0.5)
            )
            truth_insertion = (
                int(truth_release[0]) if truth_release.size else len(gripper) - 1
            )
            truth_pose = np.asarray(episode["ee_pose"], np.float32)
        predicted_grasp = selected.ee_pose[selected.alignment_index].copy()
        predicted_grasp[:3] += selected.translation_offset
        selected_release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
        )
        selected_insertion = (
            int(selected_release[0])
            if selected_release.size
            else len(selected.gripper) - 1
        )
        predicted_final = selected.ee_pose[selected_insertion].copy()
        predicted_final[:3] += selected.final_translation_offset
        if selected.final_orientation is not None:
            predicted_final[3:7] = selected.final_orientation
        selected_index = route._episode_paths(TASK).index(selected.path)
        train_charger_centers, _ = route._task_charger_measurements(TASK)
        train_socket_centers, _ = route._task_socket_measurements(TASK)
        print(
            {
                "heldout_episode": episode_index,
                "selected_episode": selected.path.name,
                "retrieval_distance": round(selected.retrieval_distance, 6),
                "grasp_position_mm": round(
                    1000
                    * float(
                        np.linalg.norm(
                            predicted_grasp[:3] - truth_pose[truth_alignment, :3]
                        )
                    ),
                    2,
                ),
                "grasp_orientation_deg": round(
                    float(
                        np.degrees(
                            quaternion_angle_xyzw(
                                predicted_grasp[None, 3:7],
                                truth_pose[truth_alignment, 3:7],
                            )[0]
                        )
                    ),
                    2,
                ),
                "final_position_mm": round(
                    1000
                    * float(
                        np.linalg.norm(
                            predicted_final[:3] - truth_pose[truth_insertion, :3]
                        )
                    ),
                    2,
                ),
                "final_orientation_deg": round(
                    float(
                        np.degrees(
                            quaternion_angle_xyzw(
                                predicted_final[None, 3:7],
                                truth_pose[truth_insertion, 3:7],
                            )[0]
                        )
                    ),
                    2,
                ),
                "final_position_vector_mm": np.round(
                    1000
                    * (predicted_final[:3] - truth_pose[truth_insertion, :3]),
                    2,
                ).tolist(),
                "start_offset_mm": np.round(
                    1000 * selected.translation_offset, 2
                ).tolist(),
                "final_offset_mm": np.round(
                    1000 * selected.final_translation_offset, 2
                ).tolist(),
            }
        )
        with np.load(selected.path) as selected_episode:
            selected_gripper = np.asarray(selected_episode["gripper"], np.float32)
        print(
            {
                "selected_episode": selected.path.name,
                "gripper_threshold_indices": {
                    str(threshold): int(
                        np.flatnonzero(selected_gripper < threshold)[0]
                    )
                    for threshold in (0.99, 0.95, 0.9, 0.75, 0.5, 0.25, 0.1)
                },
                "gripper_window": np.round(
                    selected_gripper[
                        max(0, selected.alignment_index - 8) : selected.alignment_index + 9
                    ],
                    3,
                ).tolist(),
                "gripper_changes": (
                    np.flatnonzero(np.diff(selected_gripper) != 0) + 1
                ).tolist(),
            }
        )
        charger_center, charger_axis = dark_charger_measurement(
            wrist_rgb, wrist_points
        )
        charger_patch = dark_charger_patch_feature(
            wrist_rgb, wrist_points
        )
        socket_center, socket_axis = silver_socket_measurement(
            wrist_rgb, wrist_points
        )
        specific_grasp = selected.ee_pose[selected.alignment_index, :3] + (
            charger_center - train_charger_centers[selected_index]
        )
        specific_final = selected.ee_pose[selected_insertion, :3] + (
            socket_center - train_socket_centers[selected_index]
        )
        print(
            {
                "heldout_episode": episode_index,
                "candidate_specific_grasp_mm": round(
                    1000
                    * float(
                        np.linalg.norm(
                            specific_grasp - truth_pose[truth_alignment, :3]
                        )
                    ),
                    2,
                ),
                "candidate_specific_final_mm": round(
                    1000
                    * float(
                        np.linalg.norm(
                            specific_final - truth_pose[truth_insertion, :3]
                        )
                    ),
                    2,
                ),
                "candidate_specific_grasp_vector_mm": np.round(
                    1000 * (specific_grasp - truth_pose[truth_alignment, :3]), 2
                ).tolist(),
            }
        )
        train_centers, train_axes = route._task_charger_measurements(TASK)
        train_patches = route._task_charger_patch_features(TASK)
        _, train_socket_axes = route._task_socket_measurements(TASK)
        axis_distance = np.linalg.norm(train_axes - charger_axis[None], axis=1)
        patch_distance = 1.0 - train_patches @ charger_patch
        socket_distance = np.linalg.norm(
            train_socket_axes - socket_axis[None], axis=1
        )
        global_distance = 1.0 - route._task_features(TASK) @ initial_scene_feature(
            front_rgb, wrist_rgb
        )
        candidate_ids = np.argsort(axis_distance)[:15]
        train_grasp_offsets = []
        for candidate, train_path in enumerate(route._episode_paths(TASK)):
            with np.load(train_path) as train_episode:
                train_gripper = np.asarray(train_episode["gripper"], np.float32)
                train_close = int(np.flatnonzero(train_gripper < 0.5)[0])
                train_grasp_offsets.append(
                    np.asarray(train_episode["ee_pose"][train_close, :3], np.float32)
                    - train_centers[candidate]
                )
        train_grasp_offsets = np.stack(train_grasp_offsets)
        knn_errors = {}
        knn_vectors = {}
        for neighbors in (1, 2, 3, 5, 8):
            chosen = candidate_ids[:neighbors]
            weights = 1.0 / np.maximum(axis_distance[chosen], 0.01)
            predicted = charger_center + np.average(
                train_grasp_offsets[chosen], axis=0, weights=weights
            )
            knn_errors[neighbors] = round(
                1000
                * float(
                    np.linalg.norm(predicted - truth_pose[truth_alignment, :3])
                ),
                2,
            )
            knn_vectors[neighbors] = np.round(
                1000 * (predicted - truth_pose[truth_alignment, :3]), 2
            ).tolist()
        print({
            "heldout_episode": episode_index,
            "grasp_knn_mm": knn_errors,
            "grasp_knn_vector_mm": knn_vectors,
        })
        candidate_rows = []
        for candidate in candidate_ids:
            with np.load(route._episode_paths(TASK)[int(candidate)]) as train_episode:
                train_gripper = np.asarray(train_episode["gripper"], np.float32)
                train_close = int(np.flatnonzero(train_gripper < 0.5)[0])
                train_pose = np.asarray(train_episode["ee_pose"], np.float32)
            candidate_rows.append(
                {
                    "ep": int(candidate),
                    "axis": round(float(axis_distance[candidate]), 3),
                    "patch": round(float(patch_distance[candidate]), 3),
                    "socket": round(float(socket_distance[candidate]), 3),
                    "global": round(float(global_distance[candidate]), 3),
                    "grasp_q_deg": round(
                        float(
                            np.degrees(
                                quaternion_angle_xyzw(
                                    train_pose[train_close : train_close + 1, 3:7],
                                    truth_pose[truth_alignment, 3:7],
                                )[0]
                            )
                        ),
                        1,
                    ),
                    "final_q_deg": round(
                        float(
                            np.degrees(
                                quaternion_angle_xyzw(
                                    train_pose[-1:, 3:7], truth_pose[-1, 3:7]
                                )[0]
                            )
                        ),
                        1,
                    ),
                }
            )
        print({"heldout_episode": episode_index, "axis_candidates": candidate_rows})


if __name__ == "__main__":
    main()
