from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from types import SimpleNamespace
import pytest
import sparseroute_wam.models.rlbench_trajectory_route as trajectory_route_module

from sparseroute_wam.models.rlbench_trajectory_route import (
    OpenFridgeContactStatistics,
    RLBenchTrajectoryRoute,
    SelectedTrajectory,
    dark_charger_measurement,
    dark_charger_patch_feature,
    dark_tabletop_component_centers,
    initial_scene_feature,
    open_box_lid_measurement,
    open_fridge_circle_extension,
    open_fridge_handle_surface_measurement,
    open_microwave_handle_surface_measurement,
    plug_grasp_ridge_target,
    plug_grasp_yaw_delta,
    robust_socket_residual_prediction,
    put_geometry_knn_release_offset,
    put_sparse_pixel_feature_map,
    put_sparse_pixel_grasp_xy,
    put_umbrella_endpoint_grasp_xy,
    quaternion_angle_xyzw,
    quaternion_from_rpy_xyzw,
    quaternion_multiply_xyzw,
    red_object_centroid,
    red_object_geometry,
    red_reach_target_centroid,
    red_target_centroid,
    silver_cabinet_handle_candidates,
    silver_cabinet_handle_measurement,
    silver_socket_measurement,
    umbrella_body_axis_xy,
    umbrella_body_geometry,
    umbrella_body_grasp_axis_xy,
    umbrella_scene_route_distances,
    umbrella_handle_axis_xy,
    umbrella_handle_grasp_point,
    umbrella_stand_top_measurement,
    umbrella_wrist_carry_measurement,
    umbrella_wrist_dark_signature,
    unplug_charger_measurement,
    unplug_orientation_conditioned_grasp_offset,
    bounded_plug_visual_servo_pose,
    RLBenchTrajectoryRoute,
    robust_principal_frame,
    quaternion_from_rotation_matrix_xyzw,
    bounded_quaternion_step_xyzw,
    quaternion_rotation_matrix_xyzw,
    averaged_principal_frame,
    brown_cabinet_geometry,
    plug_desired_ee_from_frozen_transform,
)


def test_robust_socket_residual_prediction_rejects_endpoint_outlier() -> None:
    features = np.zeros((12, 10), np.float32)
    features[:, 0] = np.linspace(-1.0, 1.0, len(features))
    features[:, 5:8] = np.column_stack(
        [np.linspace(0.2, 0.3, len(features)), np.zeros(len(features)), np.ones(len(features))]
    )
    expected_residual = np.asarray([0.01, -0.02, 0.03], np.float32)
    targets = features[:, 5:8] + expected_residual
    targets[-1] += np.asarray([0.20, -0.15, 0.10], np.float32)
    query = features[5].copy()
    prediction = robust_socket_residual_prediction(features, targets, query)
    expected = query[5:8] + expected_residual
    assert prediction == pytest.approx(expected, abs=0.006)


def test_robust_socket_residual_prediction_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError, match="inputs"):
        robust_socket_residual_prediction(
            np.zeros((2, 7), np.float32),
            np.zeros((2, 3), np.float32),
            np.zeros(7, np.float32),
        )


def test_plug_socket_only_endpoint_removes_charger_nuisance(monkeypatch) -> None:
    policy = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    task = "plug_charger_in_power_supply"
    geometry = np.arange(30, dtype=np.float32).reshape(3, 10)
    final_xyz = np.ones((3, 3), np.float32)
    final_quaternion = np.tile(
        np.asarray([0.0, 0.0, 0.0, 1.0], np.float32), (3, 1)
    )
    policy._plug_final_training = {
        task: (geometry.copy(), final_xyz, final_quaternion)
    }
    policy.plug_endpoint_robust_residual = True
    policy.plug_endpoint_socket_only = True
    query = np.arange(10, dtype=np.float32)

    def robust(train_features, train_targets, query_feature, alpha):
        assert train_features[:, :5] == pytest.approx(0.0)
        assert query_feature[:5] == pytest.approx(0.0)
        assert train_features[:, 5:] == pytest.approx(geometry[:, 5:])
        return np.asarray([0.2, 0.3, 0.4], np.float32)

    monkeypatch.setattr(
        trajectory_route_module, "robust_socket_residual_prediction", robust
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "ridge_observation_prediction",
        lambda *args, **kwargs: final_quaternion[0],
    )
    xyz, quaternion = policy._task_plug_final_pose(task, query)
    assert xyz == pytest.approx([0.2, 0.3, 0.4])
    assert quaternion == pytest.approx(final_quaternion[0])


def test_plug_front_keypoint_geometry_feature_uses_local_plane() -> None:
    yy, xx = np.meshgrid(
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        indexing="ij",
    )
    points = np.stack(
        (0.20 + xx * 0.001, -0.03 + yy * 0.001, np.full_like(xx, 0.97)),
        axis=-1,
    )
    feature = trajectory_route_module.plug_front_keypoint_geometry_feature(
        points,
        np.asarray([32.0, 28.0], np.float32),
    )
    assert feature is not None
    assert feature.shape == (8,)
    assert feature[:3] == pytest.approx([0.232, -0.002, 0.97], abs=1e-5)
    assert abs(float(feature[5])) == pytest.approx(1.0, abs=1e-5)
    assert feature[6:] == pytest.approx([0.5, 0.4375], abs=1e-6)


def test_plug_front_keypoint_calibration_feature_is_normalized() -> None:
    feature = trajectory_route_module.plug_front_keypoint_calibration_feature(
        np.asarray([32.0, 16.0], np.float32),
        np.asarray([3.0, 4.0], np.float32),
    )
    assert feature.shape == (11,)
    assert feature[:4] == pytest.approx([0.5, 0.25, 0.6, 0.8], abs=1e-6)
    assert feature[4:7] == pytest.approx([0.25, 0.0625, 0.125], abs=1e-6)
    assert feature[7:] == pytest.approx([0.3, 0.4, 0.15, 0.2], abs=1e-6)


def test_late_terminal_delta_weight_excludes_grasp_and_transport() -> None:
    weight = trajectory_route_module.late_terminal_delta_weight
    assert weight(72, 72, 180) == 0.0
    assert weight(159, 72, 180) == 0.0
    assert weight(160, 72, 180) == 0.0
    assert weight(170, 72, 180) == pytest.approx(0.5)
    assert weight(180, 72, 180) == 1.0
    assert weight(190, 72, 180) == 1.0


def test_bounded_plug_visual_servo_pose_respects_step_and_total_bounds() -> None:
    current = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
    nominal = current.copy()
    residual = np.asarray([0.03, 0.04, 0.0], np.float32)
    target = bounded_plug_visual_servo_pose(
        current, nominal, residual, max_step_m=0.012, max_total_m=0.015
    )
    assert np.linalg.norm(target[:3] - current[:3]) == pytest.approx(0.012)
    assert target[3:7] == pytest.approx(nominal[3:7])


def test_bounded_plug_visual_servo_pose_rejects_nonfinite_residual() -> None:
    pose = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
    with pytest.raises(ValueError, match="residual"):
        bounded_plug_visual_servo_pose(
            pose, pose, np.asarray([np.nan, 0.0, 0.0], np.float32)
        )


def test_plug_fixed_visual_release_is_idempotent_across_policy_steps() -> None:
    policy = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    policy.plug_terminal_visual_servo = True
    policy.selected_task = "plug_charger_in_power_supply"
    policy.selected = SimpleNamespace(gripper=np.asarray([0.0, 1.0], np.float32))
    policy.plug_terminal_fixed_release = True
    policy.plug_terminal_postalign_push = False
    policy.plug_terminal_visual_release_pose = np.asarray(
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], np.float32
    )
    nominal = np.asarray([9.0] * 7 + [0.0], np.float32)
    current = np.asarray([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], np.float32)
    first = policy._apply_plug_terminal_visual_servo(
        nominal, 1, current, 0.0, None, None
    )
    second = policy._apply_plug_terminal_visual_servo(
        nominal, 1, current + np.asarray([1.0, 1.0, 1.0, 0, 0, 0, 0]),
        0.0, None, None,
    )
    expected = np.concatenate([policy.plug_terminal_visual_release_pose, [1.0]])
    assert first == pytest.approx(expected)
    assert second == pytest.approx(expected)


def test_plug_fixed_release_uses_lowest_observed_residual_pose(monkeypatch) -> None:
    policy = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    policy.plug_terminal_visual_servo = True
    policy.selected_task = "plug_charger_in_power_supply"
    policy.selected = SimpleNamespace(
        gripper=np.asarray([0.0, 1.0], np.float32),
        ee_pose=np.zeros((2, 7), np.float32),
        alignment_index=0,
        path=Path("episode0.npz"),
    )
    policy.plug_terminal_postalign_push = False
    policy.plug_terminal_postalign_base_pose = None
    policy.plug_terminal_postalign_direction = None
    policy.plug_terminal_fixed_release = True
    policy.plug_terminal_visual_release_pose = None
    policy.plug_terminal_visual_best_pose = np.asarray(
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], np.float32
    )
    policy.plug_terminal_visual_best_residual_norm = 0.005
    policy.plug_terminal_visual_samples = []
    policy.plug_terminal_visual_steps = 11
    policy.plug_terminal_visual_stable_count = 0
    policy.plug_terminal_orientation_servo = False
    policy.plug_terminal_frozen_orientation_servo = False
    policy.plug_terminal_frozen_object_pose_servo = False
    policy.plug_terminal_visual_max_total_m = 0.03
    policy.plug_initial_socket_center = np.zeros(3, np.float32)
    monkeypatch.setattr(
        policy, "_plug_terminal_route_reference", lambda _path: np.zeros(3, np.float32)
    )
    monkeypatch.setattr(
        policy,
        "_plug_terminal_camera_diagnostics",
        lambda *_args: {
            "plug": {
                "xyz": np.asarray([-0.01, 0.0, 0.0], np.float32),
                "confidence": 1.0,
                "principal_frame_world": None,
            }
        },
    )
    current = np.asarray([0.9, 0.8, 0.7, 0.0, 0.0, 0.0, 1.0], np.float32)
    output = policy._apply_plug_terminal_visual_servo(
        np.zeros(8, np.float32),
        0,
        current,
        0.0,
        np.zeros((2, 2, 3), np.uint8),
        np.zeros((2, 2, 3), np.float32),
    )
    assert output[:3] == pytest.approx([0.1, 0.2, 0.3015])
    assert output[-1] == pytest.approx(1.0)
    assert policy.plug_terminal_visual_release_pose == pytest.approx(output[:7])


def test_robust_principal_frame_recovers_elongated_axis() -> None:
    x = np.linspace(-0.04, 0.04, 21, dtype=np.float32)
    points = np.stack([x, 0.1 * x, np.zeros_like(x)], axis=1)
    points = np.concatenate([points, np.asarray([[9.0, 9.0, 9.0]], np.float32)])
    result = robust_principal_frame(points)
    assert result is not None
    center, frame = result
    expected = np.asarray([1.0, 0.1, 0.0], np.float32)
    expected /= np.linalg.norm(expected)
    assert abs(float(frame[:, 0] @ expected)) > 0.99
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.isfinite(center))


def test_rotation_matrix_quaternion_roundtrip_and_bounded_step() -> None:
    angle = np.deg2rad(30.0)
    matrix = np.asarray(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        np.float32,
    )
    desired = quaternion_from_rotation_matrix_xyzw(matrix)
    assert quaternion_rotation_matrix_xyzw(desired) == pytest.approx(matrix, abs=1e-5)
    current = np.asarray([0.0, 0.0, 0.0, 1.0], np.float32)
    bounded, remaining = bounded_quaternion_step_xyzw(current, desired, 0.12)
    assert remaining == pytest.approx(angle, abs=1e-5)
    moved = float(quaternion_angle_xyzw(bounded[None], current)[0])
    assert moved == pytest.approx(0.12, abs=1e-3)


def test_averaged_principal_frame_handles_column_sign_ambiguity() -> None:
    identity = np.eye(3, dtype=np.float32)
    signed = identity.copy()
    signed[:, 0] *= -1.0
    signed[:, 1] *= -1.0
    result = averaged_principal_frame([identity, signed])
    assert result is not None
    assert result == pytest.approx(identity, abs=1e-6)
    assert np.linalg.det(result) == pytest.approx(1.0, abs=1e-6)


def test_frozen_plug_transform_reconstructs_socket_geometry() -> None:
    socket = np.asarray([0.4, -0.1, 0.95], np.float32)
    rotation = np.eye(3, dtype=np.float32)
    socket_to_plug = np.asarray([-0.03, 0.06, 0.03], np.float32)
    held_center = np.asarray([-0.01, 0.002, -0.015], np.float32)
    ee = plug_desired_ee_from_frozen_transform(
        socket, rotation, socket_to_plug, held_center
    )
    plug_center = ee + rotation @ held_center
    assert plug_center + rotation @ socket_to_plug == pytest.approx(socket)


def test_plug_postalign_push_is_bounded_then_releases_at_fixed_pose() -> None:
    policy = RLBenchTrajectoryRoute.__new__(RLBenchTrajectoryRoute)
    policy.plug_terminal_visual_servo = True
    policy.selected_task = "plug_charger_in_power_supply"
    policy.selected = SimpleNamespace(gripper=np.asarray([0.0, 1.0], np.float32))
    policy.plug_terminal_postalign_push = True
    policy.plug_terminal_postalign_base_pose = np.asarray(
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], np.float32
    )
    policy.plug_terminal_postalign_direction = np.asarray([1.0, 0.0, 0.0], np.float32)
    policy.plug_terminal_postalign_steps = 0
    policy.plug_terminal_fixed_release = True
    policy.plug_terminal_visual_release_pose = None
    target = np.zeros(8, np.float32)
    outputs = [
        policy._apply_plug_terminal_visual_servo(
            target, 1, policy.plug_terminal_postalign_base_pose, 0.0, None, None
        )
        for _ in range(7)
    ]
    assert outputs[0][0] == pytest.approx(0.101)
    assert outputs[5][0] == pytest.approx(0.106)
    assert all(output[-1] == pytest.approx(0.0) for output in outputs[:6])
    assert outputs[6][0] == pytest.approx(0.106)
    assert outputs[6][-1] == pytest.approx(1.0)
    assert policy.plug_terminal_visual_release_pose == pytest.approx(outputs[6][:7])


def test_put_geometry_knn_release_offset_is_robust_and_sparse() -> None:
    features = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.2, 0.0],
        ],
        np.float32,
    )
    offsets = np.asarray(
        [
            [0.01, -0.02, 0.10],
            [0.03, -0.01, 0.11],
            [-0.02, 0.04, 0.12],
        ],
        np.float32,
    )
    prediction, selected, distance = put_geometry_knn_release_offset(
        np.asarray([0.09, 0.0, 0.0], np.float32),
        features,
        offsets,
        neighbors=1,
    )
    assert selected.tolist() == [1]
    assert prediction == pytest.approx(offsets[1])
    assert distance.shape == (1,)
    assert np.isfinite(distance).all()


def test_put_geometry_knn_rejects_invalid_neighbor_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="neighbors"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("put_umbrella_in_umbrella_stand",),
            put_geometry_knn_neighbors=0,
        )


def test_plug_grasp_ridge_target_is_bounded_and_object_centred() -> None:
    geometry = np.arange(10, dtype=np.float32)
    center = np.asarray([0.2, -0.1, 0.8], np.float32)
    route = np.asarray([0.2, -0.1, 0.9], np.float32)
    weights = np.zeros((11, 3), np.float32)
    weights[-1] = np.asarray([0.2, 0.0, 0.1], np.float32)
    target = plug_grasp_ridge_target(
        geometry,
        center,
        route,
        np.zeros(10, np.float32),
        np.ones(10, np.float32),
        weights,
        blend_weight=1.0,
        max_shift_m=0.03,
    )
    assert np.isfinite(target).all()
    assert np.linalg.norm(target - route) == pytest.approx(0.03, abs=1e-6)
    assert target[0] > route[0]


def test_plug_grasp_yaw_delta_respects_symmetry_gate() -> None:
    weights = np.zeros((3, 2), np.float32)
    weights[-1] = np.asarray([0.0, 1.0], np.float32)
    active = plug_grasp_yaw_delta(
        np.zeros(1, np.float32),
        np.zeros(2, np.float32),
        np.asarray([0.0, 0.0, 0.0, 1.0], np.float32),
        np.zeros(2, np.float32),
        np.asarray([[1.0, 0.0]], np.float32),
        np.zeros(2, np.float32),
        np.ones(2, np.float32),
        weights,
        minimum_correction_rad=0.1,
    )
    assert active == pytest.approx(np.pi / 4.0, abs=1e-6)
    gated = plug_grasp_yaw_delta(
        np.zeros(1, np.float32),
        np.zeros(2, np.float32),
        np.asarray([0.0, 0.0, 0.0, 1.0], np.float32),
        np.zeros(2, np.float32),
        np.asarray([[1.0, 0.0]], np.float32),
        np.zeros(2, np.float32),
        np.ones(2, np.float32),
        weights,
        minimum_correction_rad=1.0,
    )
    assert gated == 0.0


def test_umbrella_scene_route_prefers_matching_object_target_geometry() -> None:
    query_body = np.asarray([0.10, 0.20, 0.95], np.float32)
    query_axis = np.asarray([1.0, 0.0], np.float32)
    query_stand = np.asarray([0.30, 0.20, 0.95], np.float32)
    route_bodies = np.asarray([
        [0.11, 0.20, 0.95],
        [0.40, -0.10, 0.95],
    ], np.float32)
    route_axes = np.asarray([[1.0, 0.0], [1.0, 0.0]], np.float32)
    route_stands = np.asarray([
        [0.01, 0.20, 0.95],
        [0.60, -0.10, 0.95],
    ], np.float32)
    distances = umbrella_scene_route_distances(
        query_body, query_axis, query_stand,
        route_bodies, route_axes, route_stands,
        np.asarray([0.0, 1.0], np.float32),
    )
    assert int(np.argmin(distances)) == 1


def test_umbrella_scene_route_masks_missing_train_geometry() -> None:
    distances = umbrella_scene_route_distances(
        np.asarray([0.0, 0.0, 1.0], np.float32),
        np.asarray([1.0, 0.0], np.float32),
        np.asarray([0.2, 0.0, 1.0], np.float32),
        np.asarray([[np.nan, 0.0, 1.0], [0.0, 0.0, 1.0]], np.float32),
        np.asarray([[1.0, 0.0], [1.0, 0.0]], np.float32),
        np.asarray([[0.2, 0.0, 1.0], [0.2, 0.0, 1.0]], np.float32),
        np.zeros(2, np.float32),
    )
    assert np.isinf(distances[0])
    assert np.isfinite(distances[1])


def _episode(
    path: Path, colour: tuple[int, int, int], pose_z: float = 0.0
) -> None:
    rgb = np.zeros((6, 12, 12, 3), dtype=np.uint8)
    rgb[:, 2:8, 3:9] = colour
    wrist = np.flip(rgb, axis=2).copy()
    pose = np.zeros((6, 7), dtype=np.float32)
    pose[:, 0] = np.arange(6) * 0.01
    pose[:, 2] = float(pose_z)
    pose[:, 6] = 1.0
    gripper = np.asarray([1, 1, 1, 0, 0, 0], dtype=np.float32)
    depth = np.ones((6, 12, 12), dtype=np.float32)
    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], 6, axis=0)
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None], 6, axis=0)
    np.savez(
        path,
        front_rgb=rgb,
        wrist_rgb=wrist,
        front_depth=depth,
        front_extrinsics=extrinsics,
        front_intrinsics=intrinsics,
        ee_pose=pose,
        gripper=gripper,
    )


def _fridge_surface(
    normal: np.ndarray = np.asarray([0.5, 0.8660254], dtype=np.float32),
    surface_xy: np.ndarray = np.asarray([0.46, 0.08], dtype=np.float32),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic neutral vertical plane with the fridge train geometry."""
    height = width = 32
    rgb = np.full((height, width, 3), [61, 60, 60], dtype=np.uint8)
    normal = np.asarray(normal, dtype=np.float32)
    normal /= np.linalg.norm(normal)
    tangent = np.asarray([-normal[1], normal[0]], dtype=np.float32)
    along = np.linspace(-0.05, 0.05, width, dtype=np.float32)
    normal_depth = np.linspace(0.0, 0.025, height, dtype=np.float32)
    height_values = np.linspace(1.26, 1.33, height, dtype=np.float32)
    points = np.zeros((height, width, 3), dtype=np.float32)
    points[..., :2] = (
        surface_xy
        + along[None, :, None] * tangent
        + normal_depth[:, None, None] * normal
    )
    points[..., 2] = height_values[:, None]
    return rgb, points


def _microwave_surface(
    normal: np.ndarray = np.asarray([0.0, 1.0], dtype=np.float32),
    surface_xy: np.ndarray = np.asarray([0.36, 0.11], dtype=np.float32),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic thin microwave door plane matching demo-0--79 geometry."""
    height = width = 48
    rgb = np.full((height, width, 3), 58, dtype=np.uint8)
    normal = np.asarray(normal, dtype=np.float32)
    normal /= np.linalg.norm(normal)
    tangent = np.asarray([-normal[1], normal[0]], dtype=np.float32)
    along = np.linspace(-0.05, 0.05, width, dtype=np.float32)
    normal_depth = np.linspace(0.0, 0.012, height, dtype=np.float32)
    points = np.zeros((height, width, 3), dtype=np.float32)
    points[..., :2] = (
        surface_xy
        + along[None, :, None] * tangent
        + normal_depth[:, None, None] * normal
    )
    points[..., 2] = np.linspace(0.84, 0.93, height, dtype=np.float32)[:, None]
    return rgb, points


def _box_lid_surface(
    centre_xy: np.ndarray = np.asarray([0.25, -0.05], dtype=np.float32),
    yaw: float = 0.0,
    grasp_z: float = 0.904,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic connected horizontal lid within the train geometry."""
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    points = np.full((64, 64, 3), np.nan, dtype=np.float32)
    axis = np.asarray([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    lateral = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    along = np.linspace(-0.06, 0.06, 23, dtype=np.float32)
    across = np.linspace(-0.044, 0.044, 16, dtype=np.float32)
    patch = np.zeros((16, 23, 3), dtype=np.float32)
    patch[..., :2] = (
        np.asarray(centre_xy, dtype=np.float32)
        + along[None, :, None] * axis
        + across[:, None, None] * lateral
    )
    patch[..., 2] = float(grasp_z) + 0.014
    points[20:36, 18:41] = patch
    rgb[20:36, 18:41] = np.asarray([90, 76, 80], dtype=np.uint8)
    return rgb, points


def _umbrella_episode(path: Path, endpoint_shift: float = 0.0) -> None:
    frames, height, width = 8, 12, 12
    front = np.full((frames, height, width, 3), (150, 120, 60), dtype=np.uint8)
    wrist = front.copy()
    front[:, 5:12, 4:8] = 68
    wrist[:, 6:12, 4:8] = 68
    depth = np.ones((frames, height, width), dtype=np.float32)
    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0)
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0)
    pose = np.zeros((frames, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, :3] = np.asarray(
        [5.5 + endpoint_shift, 5.5, 1.12], dtype=np.float32
    )
    gripper = np.asarray([1, 1, 0, 0, 0, 0, 1, 1], dtype=np.float32)
    np.savez(
        path,
        front_rgb=front,
        wrist_rgb=wrist,
        front_depth=depth,
        front_extrinsics=extrinsics,
        front_intrinsics=intrinsics,
        ee_pose=pose,
        gripper=gripper,
    )


def _umbrella_query_points(height: int = 12, width: int = 12) -> np.ndarray:
    xx, yy = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return np.stack([xx, yy, np.ones_like(xx)], axis=-1)


def _take_umbrella_episode(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((6, 128, 128, 3), 180, dtype=np.uint8)
    rgb[:, 50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    wrist = np.full_like(rgb, 120)
    pose = np.zeros((6, 7), dtype=np.float32)
    pose[:, 0] = 0.10
    pose[:, 1] = 0.20
    pose[:, 2] = 1.00
    pose[:, 6] = 1.0
    gripper = np.asarray([1, 1, 1, 0, 0, 0], dtype=np.float32)
    np.savez(path, front_rgb=rgb, wrist_rgb=wrist, ee_pose=pose, gripper=gripper)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    points[50:57, 59:63] = np.asarray([0.13, 0.16, 0.99], dtype=np.float32)
    return rgb[0], points


def test_umbrella_handle_grasp_point_selects_largest_in_distribution_component():
    rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    rgb[50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[50:57, 59:63] = np.asarray([0.23, -0.17, 0.99], dtype=np.float32)
    rgb[75:80, 90:92] = np.asarray([43, 31, 27], dtype=np.uint8)
    points[75:80, 90:92] = np.asarray([-0.3, 0.4, 0.98], dtype=np.float32)
    np.testing.assert_allclose(
        umbrella_handle_grasp_point(rgb, points),
        np.asarray([0.23, -0.17, 0.99], dtype=np.float32),
    )


def test_umbrella_handle_grasp_point_rejects_ood_colour_and_depth():
    rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    rgb[50:57, 59:63] = np.asarray([20, 60, 80], dtype=np.uint8)
    points[50:57, 59:63] = np.asarray([0.2, 0.1, 0.99], dtype=np.float32)
    assert umbrella_handle_grasp_point(rgb, points) is None
    rgb[50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[50:57, 59:63] = np.asarray([0.2, 0.1, 1.20], dtype=np.float32)
    assert umbrella_handle_grasp_point(rgb, points) is None


def test_umbrella_handle_grasp_point_scales_to_64_and_uses_route_reference():
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    points = np.full((64, 64, 3), np.nan, dtype=np.float32)
    rgb[25:29, 29:31] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[25:29, 29:31] = np.asarray([0.12, 0.18, 0.99], dtype=np.float32)
    rgb[38:41, 45:48] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[38:41, 45:48] = np.asarray([-0.25, 0.40, 0.98], dtype=np.float32)
    np.testing.assert_allclose(
        umbrella_handle_grasp_point(
            rgb, points, reference_xyz=np.asarray([0.10, 0.20, 1.0])
        ),
        np.asarray([0.12, 0.18, 0.99], dtype=np.float32),
    )


def test_umbrella_alignment_is_opt_in_and_shifts_only_grasp_xy(tmp_path: Path):
    task = "take_umbrella_out_of_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    wrist = np.full_like(front, 120)
    disabled = RLBenchTrajectoryRoute(tmp_path, (task,))
    selected_disabled = disabled.select(task, front, wrist, points, None)
    np.testing.assert_allclose(selected_disabled.translation_offset, 0.0)
    enabled = RLBenchTrajectoryRoute(
        tmp_path, (task,), umbrella_grasp_alignment=True
    )
    selected = enabled.select(task, front, wrist, points, None)
    np.testing.assert_allclose(
        selected.translation_offset,
        np.asarray([0.03, -0.04, 0.0], dtype=np.float32),
        atol=1e-6,
    )


def test_put_umbrella_reuses_observed_handle_grasp_alignment(tmp_path: Path):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path, (task,), umbrella_grasp_alignment=True
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    np.testing.assert_allclose(
        selected.translation_offset,
        np.asarray([0.03, -0.04, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    assert route.umbrella_initial_grasp is not None


def test_put_geometry_endpoint_observation_does_not_shift_grasp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        put_geometry_knn_endpoint=True,
    )
    route._task_umbrella_release_stats = lambda _task: None
    monkeypatch.setattr(
        trajectory_route_module,
        "umbrella_stand_top_measurement",
        lambda _rgb, _points: np.asarray([0.1, 0.2, 0.95], np.float32),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "umbrella_body_geometry",
        lambda _rgb, _points: None,
    )

    selected = route.select(
        task, front, np.full_like(front, 120), points, None
    )

    np.testing.assert_allclose(selected.translation_offset, 0.0, atol=1e-6)
    np.testing.assert_allclose(selected.final_translation_offset, 0.0, atol=1e-6)
    assert route.umbrella_initial_grasp is None


def test_umbrella_attachment_retry_requires_affirmative_stationary_handle(tmp_path):
    task = "take_umbrella_out_of_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        contact_dwells=True,
        umbrella_grasp_alignment=True,
        umbrella_attachment_retry=True,
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    route.grasp_dwell_complete = True
    route.cursor = selected.alignment_index + 1
    lifted = selected.ee_pose[selected.alignment_index].copy()
    lifted[:3] += selected.translation_offset
    lifted[2] += 0.10
    assert route.maybe_recover_failed_umbrella_grasp(front, points, lifted, 0.0)
    assert route.umbrella_retry_count == 1
    assert route.cursor == max(0, selected.alignment_index - 14)
    assert route.umbrella_recovery_phase == "open"
    opened, _ = route.target(lifted, 0.0)
    assert opened[7] == 1.0
    np.testing.assert_allclose(opened[:2], lifted[:2], atol=1e-7)
    assert np.isclose(opened[2] - lifted[2], 0.0015)
    assert float(np.linalg.norm(opened[:3] - lifted[:3])) > 0.0
    assert route.umbrella_recovery_phase == "open"
    route.target(lifted, 1.0)
    assert route.umbrella_recovery_phase == "approach"


def test_umbrella_attachment_retry_does_not_fire_for_lifted_or_missing_handle(tmp_path):
    task = "take_umbrella_out_of_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        contact_dwells=True,
        umbrella_grasp_alignment=True,
        umbrella_attachment_retry=True,
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    route.grasp_dwell_complete = True
    route.cursor = selected.alignment_index + 1
    lifted = selected.ee_pose[selected.alignment_index].copy()
    lifted[:3] += selected.translation_offset
    lifted[2] += 0.10
    moved_points = points.copy()
    finite = np.all(np.isfinite(moved_points), axis=-1)
    moved_points[finite, 0] += 0.08
    assert not route.maybe_recover_failed_umbrella_grasp(
        front, moved_points, lifted, 0.0
    )
    blank = np.full_like(front, 180)
    assert not route.maybe_recover_failed_umbrella_grasp(blank, points, lifted, 0.0)
    assert route.umbrella_retry_count == 0


def test_put_umbrella_attachment_retry_does_not_require_contact_dwell(
    tmp_path, capsys
):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        umbrella_grasp_alignment=True,
        umbrella_attachment_retry=True,
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    assert not route.grasp_dwell_complete
    route.cursor = selected.alignment_index + 1
    lifted = selected.ee_pose[selected.alignment_index].copy()
    lifted[:3] += selected.translation_offset
    lifted[2] += 0.06

    assert not route.maybe_recover_failed_umbrella_grasp(
        front, None, lifted, 0.0
    )
    assert not route.maybe_recover_failed_umbrella_grasp(
        front, None, lifted, 0.0
    )
    output = capsys.readouterr().out
    assert output.count("reason=missing_front_points") == 1

    assert route.maybe_recover_failed_umbrella_grasp(
        front, points, lifted, 0.0
    )
    assert route.umbrella_retry_count == 1
    assert route.umbrella_recovery_phase == "open"


def test_put_attachment_probe_locks_cursor_before_large_route_jump(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        umbrella_grasp_alignment=True,
        umbrella_attachment_retry=True,
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    route.cursor = selected.alignment_index + 1
    observed = selected.ee_pose[selected.alignment_index].copy()
    observed[:3] += selected.translation_offset
    observed[2] += 0.0129
    assert not route.maybe_recover_failed_umbrella_grasp(
        front, points, observed, 0.0
    )
    assert route.umbrella_recovery_phase == "probe_lift"
    assert route.umbrella_attachment_probe_pose is not None
    locked_cursor = route.cursor
    probe_target, probe_index = route.target(observed, 0.0, lookahead=40)
    assert probe_index == locked_cursor
    assert route.cursor == locked_cursor
    assert probe_target[7] == 0.0
    assert np.isclose(probe_target[2] - observed[2], 0.04)
    probed_pose = route.umbrella_attachment_probe_pose.copy()
    assert route.maybe_recover_failed_umbrella_grasp(
        front, points, probed_pose, 0.0
    )
    assert route.umbrella_retry_count == 1
    assert route.umbrella_recovery_phase == "open"


def test_put_body_attachment_retry_handles_missing_small_handle(
    tmp_path, monkeypatch
):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    for episode_index in range(16):
        _umbrella_episode(directory / f"episode{episode_index}.npz")
    front = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    points = _umbrella_query_points()
    body = (
        np.asarray([0.12, 0.18, 0.98], np.float32),
        np.asarray([1.0, 0.0], np.float32),
        32,
        4.0,
        0.2,
    )
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_handle_grasp_point",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_body_geometry",
        lambda *_args, **_kwargs: body,
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        umbrella_attachment_retry=True,
        put_body_route_alignment=True,
        put_body_attachment_retry=True,
    )
    selected = route.select(task, front, np.full_like(front, 120), points, None)
    assert route.umbrella_initial_grasp is None
    np.testing.assert_allclose(route.umbrella_initial_body_center, body[0])
    route.cursor = selected.alignment_index + 1
    lifted = selected.ee_pose[selected.alignment_index].copy()
    lifted[:3] += selected.translation_offset
    lifted[2] += 0.10

    assert route.maybe_recover_failed_umbrella_grasp(
        front, points, lifted, 0.0
    )
    assert route.umbrella_retry_count == 1
    assert route.umbrella_recovery_phase == "open"


def test_put_sparse_pixel_adapter_is_finite_and_spatially_coherent():
    rgb = np.full((8, 8, 3), 180, dtype=np.uint8)
    rgb[3:5, 4:6] = np.asarray([45, 32, 27], np.uint8)
    points = np.zeros((8, 8, 3), np.float32)
    yy, xx = np.meshgrid(
        np.linspace(-0.1, 0.1, 8), np.linspace(-0.1, 0.1, 8), indexing="ij"
    )
    points[..., 0], points[..., 1], points[..., 2] = xx, yy, 0.96
    feature = put_sparse_pixel_feature_map(rgb, points)
    assert feature.shape == (8, 8, 16)
    mean = np.zeros(16, np.float32)
    scale = np.ones(16, np.float32)
    classifier = np.zeros(17, np.float32)
    classifier[1 + 9] = -1.0  # prefer low-intensity pixels
    prediction = put_sparse_pixel_grasp_xy(
        rgb, points, mean, scale, classifier,
        np.asarray([0.002, -0.003], np.float32), 3,
    )
    assert prediction is not None
    assert prediction.shape == (2,)
    assert np.all(np.isfinite(prediction))


def test_put_endpoint_adapter_returns_finite_equivariant_target(monkeypatch):
    rgb = np.full((16, 16, 3), 72, dtype=np.uint8)
    points = np.zeros((16, 16, 3), np.float32)
    yy, xx = np.meshgrid(
        np.linspace(-0.1, 0.1, 16), np.linspace(-0.1, 0.1, 16),
        indexing="ij",
    )
    points[..., 0], points[..., 1], points[..., 2] = xx, yy, 0.97
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_body_geometry",
        lambda *_args, **_kwargs: (
            np.asarray([0.0, 0.0, 0.97], np.float32),
            np.asarray([1.0, 0.0], np.float32), 40, 4.0, 0.2,
        ),
    )
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_stand_top_measurement",
        lambda *_args, **_kwargs: np.asarray([0.0, 0.08, 1.0], np.float32),
    )
    classifier_mean = np.zeros(29, np.float32)
    classifier_scale = np.ones(29, np.float32)
    classifier_weights = np.zeros(30, np.float32)
    regression_mean = np.zeros(31, np.float32)
    regression_scale = np.ones(31, np.float32)
    regression_weights = np.zeros((32, 2), np.float32)
    regression_weights[0] = np.asarray([0.05, -0.01], np.float32)
    prediction = put_umbrella_endpoint_grasp_xy(
        rgb, points, 0.04, 0.035,
        classifier_mean, classifier_scale, classifier_weights,
        regression_mean, regression_scale, regression_weights,
    )
    assert prediction is not None
    np.testing.assert_allclose(prediction, [0.05, -0.01], atol=1e-6)


def test_put_post_release_retry_is_single_shot_and_observation_gated(
    tmp_path: Path, monkeypatch
):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    wrist = np.full_like(front, 120)
    body = (
        np.asarray([0.15, 0.18, 0.98], np.float32),
        np.asarray([1.0, 0.0], np.float32),
        32,
        4.0,
        0.2,
    )
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_body_geometry",
        lambda *_args, **_kwargs: body,
    )
    route = RLBenchTrajectoryRoute(tmp_path, (task,), put_post_release_retry=True)
    selected = route.select(task, front, wrist, points, None)
    route.cursor = len(selected.ee_pose) - 1
    route.put_guard_release_authorized = True

    target, index = route.target(selected.ee_pose[-1], 1.0, front_rgb=front,
                                 wrist_rgb=wrist, front_points=points)
    assert index == 0
    assert target[7] == 1.0
    assert route.put_post_release_retry_count == 1
    assert route.alternate_reset_active
    assert not route.maybe_recover_failed_put_release(
        front, wrist, points, None, 1.0
    )


def test_put_post_release_retry_rejects_missing_body(tmp_path: Path, monkeypatch):
    task = "put_umbrella_in_umbrella_stand"
    directory = tmp_path / task / "variation0"
    directory.mkdir(parents=True)
    front, points = _take_umbrella_episode(directory / "episode0.npz")
    wrist = np.full_like(front, 120)
    route = RLBenchTrajectoryRoute(tmp_path, (task,), put_post_release_retry=True)
    selected = route.select(task, front, wrist, points, None)
    route.cursor = len(selected.ee_pose) - 1
    route.put_guard_release_authorized = True
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_body_geometry",
        lambda *_args, **_kwargs: None,
    )
    assert not route.maybe_recover_failed_put_release(
        front, wrist, points, None, 1.0
    )
    assert route.put_post_release_retry_count == 0
    assert route.put_post_release_retry_rejection == "released_body_not_observable"


def test_initial_scene_feature_is_finite_and_normalized():
    image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    feature = initial_scene_feature(image, np.flip(image, axis=1), 8)
    assert np.all(np.isfinite(feature))
    assert np.isclose(np.linalg.norm(feature), 1.0)


def test_quaternion_angle_is_sign_invariant():
    values = np.asarray([[0, 0, 0, 1], [0, 0, 0, -1]], dtype=np.float32)
    np.testing.assert_allclose(
        quaternion_angle_xyzw(values, np.asarray([0, 0, 0, 1])), 0.0
    )


def test_endpoint_rotation_delta_composes_in_xyzw_order():
    identity = np.asarray([0, 0, 0, 1], dtype=np.float32)
    quarter_turn = quaternion_from_rpy_xyzw(
        np.asarray([0, 0, np.pi / 2], dtype=np.float32)
    )
    composed = quaternion_multiply_xyzw(identity, quarter_turn)
    np.testing.assert_allclose(composed, quarter_turn, atol=1e-6)


def test_red_object_centroid_uses_only_aligned_red_points():
    rgb = np.zeros((6, 6, 3), dtype=np.uint8)
    rgb[1:3, 1:3, 0] = 220
    rgb[3:6, 3:6, 0] = 220
    rgb[3:6, 3:6, 1] = 110
    points = np.zeros((6, 6, 3), dtype=np.float32)
    points[1:3, 1:3] = np.asarray([0.2, -0.1, 0.8], dtype=np.float32)
    points[3:6, 3:6] = np.asarray([0.5, 0.3, 1.0], dtype=np.float32)
    np.testing.assert_allclose(
        red_object_centroid(rgb, points), np.asarray([0.2, -0.1, 0.8])
    )


def test_red_reach_target_centroid_has_no_height_restriction():
    rgb = np.zeros((6, 6, 3), dtype=np.uint8)
    rgb[2:5, 1:4, 0] = 220
    points = np.zeros((6, 6, 3), dtype=np.float32)
    points[2:5, 1:4] = np.asarray([0.3, -0.2, 1.25], dtype=np.float32)
    np.testing.assert_allclose(
        red_reach_target_centroid(rgb, points), np.asarray([0.3, -0.2, 1.25])
    )


def test_red_target_centroid_uses_elevated_component():
    rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    rgb[0:2, 0:2, 0] = 220
    rgb[3:5, 3:5, 0] = 90
    points = np.zeros((5, 5, 3), dtype=np.float32)
    points[0:2, 0:2] = np.asarray([0.1, 0.2, 0.8], dtype=np.float32)
    points[3:5, 3:5] = np.asarray([0.4, -0.2, 1.0], dtype=np.float32)
    np.testing.assert_allclose(
        red_target_centroid(rgb, points), np.asarray([0.4, -0.2, 1.0])
    )


def test_umbrella_stand_and_wrist_signature_use_dark_neutral_geometry():
    rgb = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    rgb[5:12, 4:8] = 68
    points = _umbrella_query_points()
    np.testing.assert_allclose(
        umbrella_stand_top_measurement(rgb, points),
        np.asarray([5.5, 5.5, 1.0], dtype=np.float32),
    )
    signature = umbrella_wrist_dark_signature(rgb)
    assert signature is not None
    assert signature.shape == (2,)
    assert np.all(np.isfinite(signature))


def test_dark_charger_ignores_large_border_components():
    rgb = np.full((12, 12, 3), 180, dtype=np.uint8)
    rgb[:, 0:2] = 0
    rgb[5:7, 5:8] = 10
    points = np.zeros((12, 12, 3), dtype=np.float32)
    points[:, 0:2] = np.asarray([0.1, 0.1, 1.4], dtype=np.float32)
    points[5:7, 5:8] = np.asarray([0.3, -0.2, 0.8], dtype=np.float32)
    center, axis = dark_charger_measurement(rgb, points)
    np.testing.assert_allclose(center, np.asarray([0.3, -0.2, 0.8]))
    assert np.isclose(np.linalg.norm(axis), 1.0)


def test_dark_charger_ignores_out_of_workspace_depth_artifacts():
    rgb = np.full((16, 16, 3), 180, dtype=np.uint8)
    rgb[1:6, 1:7] = 5
    rgb[9:12, 9:13] = 10
    points = np.full((16, 16, 3), np.nan, dtype=np.float32)
    points[1:6, 1:7] = np.asarray([-2.5, 0.4, 0.80], dtype=np.float32)
    points[9:12, 9:13] = np.asarray([0.25, -0.12, 0.80], dtype=np.float32)
    center, axis = dark_charger_measurement(rgb, points)
    np.testing.assert_allclose(center, np.asarray([0.25, -0.12, 0.80]))
    assert np.isclose(np.linalg.norm(axis), 1.0)
    feature = dark_charger_patch_feature(rgb, points)
    assert feature is not None
    assert np.isclose(np.linalg.norm(feature), 1.0)


def test_dark_charger_patch_feature_is_normalized():
    rgb = np.full((16, 16, 3), 180, dtype=np.uint8)
    rgb[6:9, 7:11] = np.asarray([10, 20, 30], dtype=np.uint8)
    points = np.zeros((16, 16, 3), dtype=np.float32)
    points[6:9, 7:11] = np.asarray([0.2, -0.1, 0.8], dtype=np.float32)
    feature = dark_charger_patch_feature(rgb, points)
    assert feature.shape == (16 * 16 * 3,)
    assert np.isclose(np.linalg.norm(feature), 1.0)


def test_dark_tabletop_centers_reject_out_of_workspace_depth_artifacts():
    rgb = np.full((16, 16, 3), 180, dtype=np.uint8)
    rgb[1:6, 1:7] = 5
    rgb[9:12, 9:13] = 10
    points = np.full((16, 16, 3), np.nan, dtype=np.float32)
    points[1:6, 1:7] = np.asarray([0.4, 2.5, 0.80], dtype=np.float32)
    points[9:12, 9:13] = np.asarray([0.25, -0.12, 0.80], dtype=np.float32)
    centers = dark_tabletop_component_centers(rgb, points)
    assert len(centers) == 1
    np.testing.assert_allclose(centers[0], np.asarray([0.25, -0.12, 0.80]))


def test_unplug_charger_uses_elevated_wrist_component_only():
    rgb = np.full((16, 16, 3), 180, dtype=np.uint8)
    rgb[5:8, 7:12] = 10
    rgb[11:13, 2:5] = 10
    points = np.full((16, 16, 3), np.nan, dtype=np.float32)
    points[5:8, 7:12] = np.asarray([0.25, -0.10, 0.981], dtype=np.float32)
    points[11:13, 2:5] = np.asarray([0.30, 0.20, 0.80], dtype=np.float32)
    center, axis, pixel_center, component_size = unplug_charger_measurement(rgb, points)
    np.testing.assert_allclose(center, np.asarray([0.25, -0.10, 0.981]))
    np.testing.assert_allclose(pixel_center, np.asarray([9.0, 6.0]))
    assert component_size == 15
    assert np.isclose(np.linalg.norm(axis), 1.0)


def test_unplug_charger_rejects_tabletop_height():
    rgb = np.full((10, 10, 3), 180, dtype=np.uint8)
    rgb[3:7, 3:7] = 10
    points = np.full((10, 10, 3), np.nan, dtype=np.float32)
    points[3:7, 3:7] = np.asarray([0.2, 0.1, 0.80], dtype=np.float32)
    assert unplug_charger_measurement(rgb, points) is None


def test_unplug_grasp_offset_uses_contact_orientation_and_center():
    centers = np.asarray(
        [[0.0, 0.0], [0.02, 0.0], [0.50, 0.50]], dtype=np.float32
    )
    quaternions = np.asarray(
        [
            [0, 0, 0, 1],
            [0, 0, 0, -1],
            [0, 0, np.sqrt(0.5), np.sqrt(0.5)],
        ],
        dtype=np.float32,
    )
    offsets = np.asarray(
        [[-0.030, -0.010, -0.007], [-0.032, -0.012, -0.009], [0.2, 0.2, 0.1]],
        dtype=np.float32,
    )
    prediction, distances = unplug_orientation_conditioned_grasp_offset(
        centers,
        quaternions,
        offsets,
        np.asarray([0.01, 0.0], dtype=np.float32),
        np.asarray([0, 0, 0, 1], dtype=np.float32),
        neighbors=2,
    )
    np.testing.assert_allclose(prediction[:2], np.asarray([-0.031, -0.011]))
    assert prediction[2] == np.median(offsets[:, 2])
    assert distances[2] > distances[:2].max()


def test_silver_socket_measurement_uses_neutral_elevated_points():
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[2:5, 3:7] = 180
    rgb[6:, :2] = np.asarray([200, 80, 30], dtype=np.uint8)
    points = np.zeros((8, 8, 3), dtype=np.float32)
    points[2:5, 3:7] = np.asarray([0.4, 0.1, 1.0], dtype=np.float32)
    points[6:, :2] = np.asarray([0.7, 0.2, 1.0], dtype=np.float32)
    center, axis = silver_socket_measurement(rgb, points)
    np.testing.assert_allclose(center, np.asarray([0.4, 0.1, 1.0]))
    assert np.isclose(np.linalg.norm(axis), 1.0)


def test_silver_cabinet_handle_measurement_prefers_expected_component():
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    rgb[3:7, 4:6] = 88
    points[3:7, 4:6] = np.asarray([0.21, 0.09, 0.85], np.float32)
    rgb[7:10, 8:10] = 92
    points[7:10, 8:10] = np.asarray([0.30, 0.20, 0.85], np.float32)
    assert len(silver_cabinet_handle_candidates(rgb, points)) == 2
    center = silver_cabinet_handle_measurement(
        rgb, points, np.asarray([0.20, 0.10, 0.85]), max_distance_m=0.035
    )
    np.testing.assert_allclose(center, np.asarray([0.21, 0.09, 0.85]))


def test_silver_cabinet_handle_measurement_rejects_ood_shift():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    points = np.full((10, 10, 3), np.nan, dtype=np.float32)
    rgb[3:6, 4:6] = 90
    points[3:6, 4:6] = np.asarray([0.28, 0.10, 0.85], np.float32)
    assert silver_cabinet_handle_measurement(
        rgb, points, np.asarray([0.20, 0.10, 0.85]), max_distance_m=0.035
    ) is None


def test_silver_cabinet_handle_broad_mode_recovers_bright_component():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    points = np.full((10, 10, 3), np.nan, dtype=np.float32)
    rgb[3:7, 4:7] = np.asarray([158, 150, 153], dtype=np.uint8)
    points[3:7, 4:7] = np.asarray([0.22, 0.11, 0.91], np.float32)
    expected = np.asarray([0.21, 0.10, 0.90], np.float32)
    assert silver_cabinet_handle_measurement(rgb, points, expected) is None
    center = silver_cabinet_handle_measurement(
        rgb, points, expected, max_distance_m=0.08, broad=True
    )
    np.testing.assert_allclose(center, np.asarray([0.22, 0.11, 0.91]))


def test_brown_cabinet_geometry_recovers_world_xy_long_axis():
    height, width = 24, 40
    rgb = np.zeros((height, width, 3), np.uint8)
    points = np.full((height, width, 3), np.nan, np.float32)
    expected_axis = np.asarray([2.0 ** -0.5, 2.0 ** -0.5], np.float32)
    short_axis = np.asarray([-expected_axis[1], expected_axis[0]], np.float32)
    for y in range(7, 17):
        for x in range(5, 35):
            rgb[y, x] = [68, 43, 34]
            points[y, x, :2] = (
                0.006 * (x - 20) * expected_axis
                + 0.003 * (y - 12) * short_axis
            )
            points[y, x, 2] = 0.83
    measured = brown_cabinet_geometry(rgb, points)
    assert measured is not None
    center, axis, count, ratio = measured
    assert count == 300
    assert ratio > 20.0
    assert abs(float(axis @ expected_axis)) > 0.999
    np.testing.assert_allclose(center[2], 0.83, atol=1e-6)


def test_slide_outcome_diagnostic_tracks_visible_handle_without_action(capsys, tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("slide_cabinet_open",), slide_outcome_diagnostics=True
    )
    pose = np.zeros((4, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[2, :3] = np.asarray([0.20, 0.10, 0.85], np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0,
        ee_pose=pose, gripper=np.asarray([1, 1, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    route.slide_reference_center = np.asarray([0.20, 0.10, 0.85], np.float32)
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    rgb[3:7, 4:6] = 88
    points[3:7, 4:6] = np.asarray([0.20, 0.10, 0.85], np.float32)
    route.observe_slide_outcome(rgb, points, pose[2], 1.0)
    points[3:7, 4:6] = np.asarray([0.23, 0.10, 0.85], np.float32)
    route.observe_slide_outcome(rgb, points, pose[2], 0.0)
    np.testing.assert_allclose(
        route.slide_diagnostic_last_handle - route.slide_diagnostic_initial_handle,
        [0.03, 0.0, 0.0], atol=1e-6,
    )
    assert "slide outcome diagnostic" in capsys.readouterr().out


def test_slide_outcome_diagnostic_is_default_off(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("slide_cabinet_open",))
    route.observe_slide_outcome(
        np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.float32),
        np.asarray([0, 0, 0, 0, 0, 0, 1], np.float32), 1.0,
    )
    assert route.slide_diagnostic_steps == 0


def test_slide_observed_pull_completion_extends_only_attached_short_pull(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("slide_cabinet_open",), slide_observed_pull_completion=True
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    poses[:, 0] = [0.0, 0.0, 0.03, 0.06, 0.06]
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.asarray([0.04, 0.0, 0.0], np.float32)
    route.slide_diagnostic_last_handle = np.asarray([0.08, 0.0, 0.0], np.float32)
    requested = np.concatenate([current, [1.0]]).astype(np.float32)
    extended = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    assert extended[7] == 0.0
    assert np.isclose(np.linalg.norm(extended[:3] - current[:3]), 0.004)
    assert np.isclose(route.slide_pull_completion_distance, 0.004)


def test_slide_observed_pull_completion_rejects_detached_handle(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("slide_cabinet_open",), slide_observed_pull_completion=True
    )
    poses = np.zeros((5, 7), np.float32); poses[:, 6] = 1.0; poses[:, 0] = np.arange(5) * .02
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.asarray([0.0, 0.0, 0.0], np.float32)
    route.slide_diagnostic_last_handle = np.asarray([0.0, 0.08, 0.0], np.float32)
    requested = np.concatenate([current, [1.0]]).astype(np.float32)
    np.testing.assert_array_equal(
        route.maybe_complete_observed_slide_pull(requested, current, 0.0), requested
    )


def test_slide_observed_release_holds_live_pose_for_masked_completed_pull(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_pull_completion=True,
        slide_observed_release_route_indices=(56,),
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    poses[:, 0] = [0.0, 0.0, 0.03, 0.07, 0.09]
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode56.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.asarray([0.0, 0.0, 0.0], np.float32)
    route.slide_diagnostic_last_handle = np.asarray([0.07, 0.0, 0.0], np.float32)
    requested = np.concatenate([poses[4], [1.0]]).astype(np.float32)
    released = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    np.testing.assert_allclose(released[:7], poses[4])
    assert released[7] == 1.0
    assert route.slide_observed_release_latched

    # A following stale route frame must not close the gripper again, even
    # after the observation already reports an open gripper.
    stale_closed = np.concatenate([poses[4], [0.0]]).astype(np.float32)
    latched = route.maybe_complete_observed_slide_pull(stale_closed, current, 1.0)
    np.testing.assert_allclose(latched[:7], poses[4])
    assert latched[7] == 1.0


def test_slide_observed_release_bypasses_stalled_pre_release_cursor(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_pull_completion=True,
        slide_observed_release_route_indices=(56,),
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode56.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32),
        alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.zeros(3, np.float32)
    route.slide_diagnostic_last_handle = np.asarray(
        [0.061, 0.0, 0.0], np.float32
    )
    still_closed = np.concatenate([poses[3], [0.0]]).astype(np.float32)
    released = route.maybe_complete_observed_slide_pull(
        still_closed, current, 0.0
    )
    np.testing.assert_allclose(released[:7], current)
    assert released[7] == 1.0


def test_slide_observed_release_rejects_single_frame_displacement_spike(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_pull_completion=True,
        slide_observed_release_route_indices=(56,),
        slide_observed_release_confirmations=2,
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode56.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32),
        alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.zeros(3, np.float32)
    requested = np.concatenate([poses[4], [1.0]]).astype(np.float32)

    route.slide_diagnostic_last_handle = np.asarray([0.062, 0.0, 0.0], np.float32)
    first = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    assert first[7] == 0.0
    assert route.slide_observed_release_confirmation_count == 1
    assert not route.slide_observed_release_latched

    route.slide_diagnostic_last_handle = np.asarray([0.044, 0.0, 0.0], np.float32)
    second = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    assert second[7] == 0.0
    assert route.slide_observed_release_confirmation_count == 0
    assert not route.slide_observed_release_latched

    route.slide_diagnostic_last_handle = np.asarray([0.063, 0.0, 0.0], np.float32)
    route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    route.slide_diagnostic_last_handle = np.asarray([0.064, 0.0, 0.0], np.float32)
    confirmed = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    assert confirmed[7] == 1.0
    assert route.slide_observed_release_latched


def test_slide_observed_release_does_not_change_unmasked_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_pull_completion=True,
        slide_observed_release_route_indices=(56,),
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    poses[:, 0] = [0.0, 0.0, 0.03, 0.07, 0.09]
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode55.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    current = poses[3].copy()
    route.slide_diagnostic_initial_handle = np.asarray([0.0, 0.0, 0.0], np.float32)
    route.slide_diagnostic_last_handle = np.asarray([0.07, 0.0, 0.0], np.float32)
    requested = np.concatenate([poses[4], [1.0]]).astype(np.float32)
    np.testing.assert_array_equal(
        route.maybe_complete_observed_slide_pull(requested, current, 0.0), requested
    )


def test_open_fridge_arc_extension_can_be_train_route_masked(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_arc_extension_m=0.01,
        open_fridge_arc_extension_route_indices=(27, 54),
        max_train_episode_index=63,
    )
    assert route._open_fridge_arc_extension_active(tmp_path / "episode27.npz")
    assert route._open_fridge_arc_extension_active(tmp_path / "episode54.npz")
    assert not route._open_fridge_arc_extension_active(tmp_path / "episode57.npz")


def test_terminal_extension_can_be_task_and_train_route_masked(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_microwave", "open_box"),
        terminal_extension_m=0.01,
        terminal_extension_tasks=("open_microwave",),
        terminal_extension_route_indices=(23,),
        max_train_episode_index=63,
    )
    assert route._terminal_extension_active(
        "open_microwave", tmp_path / "episode23.npz"
    )
    assert not route._terminal_extension_active(
        "open_microwave", tmp_path / "episode24.npz"
    )
    assert not route._terminal_extension_active("open_box", tmp_path / "episode23.npz")


def test_slide_observed_release_respects_configured_displacement(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_pull_completion=True,
        slide_observed_release_route_indices=(56,),
        slide_observed_release_displacement_m=0.067,
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode56.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    route.slide_diagnostic_initial_handle = np.zeros(3, np.float32)
    route.slide_diagnostic_last_handle = np.asarray([0.063, 0.0, 0.0], np.float32)
    current = poses[3].copy()
    requested = np.concatenate([poses[4], [1.0]]).astype(np.float32)
    deferred = route.maybe_complete_observed_slide_pull(requested, current, 0.0)
    np.testing.assert_allclose(deferred[:7], requested[:7])
    assert deferred[7] == 0.0


def test_slide_observed_axis_projects_remaining_pull_for_masked_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_observed_axis_route_indices=(56,),
        max_train_episode_index=63,
    )
    poses = np.zeros((5, 7), np.float32)
    poses[:, 6] = 1.0
    poses[:, 0] = [0.0, 0.0, 0.0, 0.04, 0.08]
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode56.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=np.asarray([1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=2,
    )
    route.selected_task = "slide_cabinet_open"
    route.slide_observed_axis_origin_pose = poses[2].copy()
    route.slide_observed_axis_unit = np.asarray([0.0, 1.0], np.float32)
    projected = route._apply_slide_observed_axis_target(poses[4], 4, 0.0)
    np.testing.assert_allclose(projected[:3], [0.0, 0.08, 0.0], atol=1e-6)
    np.testing.assert_allclose(projected[3:7], poses[2, 3:7])


def test_slide_handle_alignment_rigidly_shifts_grasp_and_pull(tmp_path: Path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_handle_alignment=True,
        slide_alignment_max_shift_m=0.035,
    )
    pose = np.zeros((6, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[3, :3] = np.asarray([0.20, 0.10, 0.83])
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=np.asarray([1, 1, 1, 0, 0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.asarray([0.01, 0.0, 0.0], np.float32),
        alignment_index=3,
    )
    route.selected_task = "slide_cabinet_open"
    route.slide_reference_center = np.asarray([0.20, 0.10, 0.85], np.float32)
    route.cursor = 2
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    rgb[3:7, 4:6] = 88
    points[3:7, 4:6] = np.asarray([0.212, 0.094, 0.852], np.float32)
    assert route.maybe_align_slide_handle(rgb, points, pose[3], 1.0)
    correction = np.asarray([0.012, -0.006, 0.002], np.float32)
    np.testing.assert_allclose(route.selected.translation_offset, correction, atol=1e-6)
    np.testing.assert_allclose(
        route.selected.final_translation_offset,
        np.asarray([0.01, 0.0, 0.0]) + correction,
        atol=1e-6,
    )
    assert not route.maybe_align_slide_handle(rgb, points, pose[3], 1.0)


def test_slide_global_train_prior_fallback_is_opt_in(tmp_path: Path):
    pose = np.zeros((6, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[3, :3] = np.asarray([0.20, 0.10, 0.83])
    local_offset = np.asarray([-0.006, 0.002, 0.045], np.float32)
    reference_center = pose[3, :3] + local_offset
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    rgb[3:7, 4:6] = 88
    points[3:7, 4:6] = reference_center + np.asarray([0.05, 0.0, 0.0])

    def build(fallback: float) -> RLBenchTrajectoryRoute:
        route = RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_handle_alignment=True,
            slide_alignment_max_shift_m=0.035,
            slide_global_fallback_max_shift_m=fallback,
        )
        route.selected = SelectedTrajectory(
            path=tmp_path / "episode0.npz",
            retrieval_distance=0.0,
            ee_pose=pose,
            gripper=np.asarray([1, 1, 1, 0, 0, 1], np.float32),
            translation_offset=np.zeros(3, np.float32),
            final_translation_offset=np.zeros(3, np.float32),
            alignment_index=3,
        )
        route.selected_task = "slide_cabinet_open"
        route.slide_reference_center = reference_center.copy()
        route.cursor = 2
        route._slide_handle_references["slide_cabinet_open"] = np.asarray(
            [reference_center], np.float32
        )
        route._slide_handle_local_offsets["slide_cabinet_open"] = local_offset.copy()
        return route

    disabled = build(0.0)
    assert not disabled.maybe_align_slide_handle(rgb, points, pose[3], 1.0)
    enabled = build(0.08)
    assert enabled.maybe_align_slide_handle(rgb, points, pose[3], 1.0)
    np.testing.assert_allclose(
        enabled.selected.translation_offset,
        np.asarray([0.05, 0.0, 0.0], np.float32),
        atol=1e-6,
    )


def test_slide_train_episode_boundary_is_hard_capped_at_79(tmp_path: Path):
    task_root = tmp_path / "slide_cabinet_open" / "variation1"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode79.npz", (40, 30, 20))
    _episode(task_root / "episode80.npz", (50, 40, 30))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("slide_cabinet_open",), max_train_episode_index=89
    )
    assert [path.name for path in route._episode_paths("slide_cabinet_open")] == [
        "episode79.npz"
    ]


def test_slide_preclose_reach_gate_is_opt_in_and_waits_for_observed_pose(
    tmp_path: Path,
):
    pose = np.zeros((4, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 0] = np.asarray([0.00, 0.02, 0.04, 0.06], np.float32)

    def build(gate: float) -> RLBenchTrajectoryRoute:
        route = RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_preclose_reach_gate_m=gate,
        )
        route.selected = SelectedTrajectory(
            path=tmp_path / "episode0.npz",
            retrieval_distance=0.0,
            ee_pose=pose,
            gripper=np.asarray([1, 1, 1, 0], np.float32),
            translation_offset=np.zeros(3, np.float32),
            final_translation_offset=np.zeros(3, np.float32),
            alignment_index=3,
        )
        route.selected_task = "slide_cabinet_open"
        route.cursor = 2
        return route

    far_pose = pose[3].copy()
    far_pose[0] -= 0.02
    disabled_target, _ = build(0.0).target(far_pose, 1.0, lookahead=1)
    enabled = build(0.008)
    waiting_target, waiting_index = enabled.target(far_pose, 1.0, lookahead=1)
    closing_target, closing_index = enabled.target(pose[3], 1.0, lookahead=1)
    assert disabled_target[7] == 0.0
    assert waiting_index == closing_index == 3
    assert waiting_target[7] == 1.0
    assert closing_target[7] == 0.0


def test_slide_preclose_reach_gate_never_reopens_a_closed_gripper(tmp_path: Path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_preclose_reach_gate_m=0.008,
    )
    pose = np.zeros((4, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[3, 0] = 0.06
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=np.asarray([1, 1, 1, 0], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32),
        alignment_index=3,
    )
    route.selected_task = "slide_cabinet_open"
    route.cursor = 2
    far_pose = pose[3].copy()
    far_pose[0] -= 0.02
    target, target_index = route.target(far_pose, 0.0, lookahead=1)
    assert target_index == 3
    assert target[7] == 0.0


def test_put_preclose_reach_gate_delays_close_until_calibrated_grasp(tmp_path: Path):
    pose = np.zeros((4, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, :3] = np.asarray(
        [[0.18, 0.04, 1.29], [0.10, 0.10, 1.15], [0.02, 0.19, 0.98], [-0.03, 0.225, 0.952]],
        np.float32,
    )

    def build(gate: float) -> RLBenchTrajectoryRoute:
        route = RLBenchTrajectoryRoute(
            tmp_path,
            ("put_umbrella_in_umbrella_stand",),
            put_preclose_reach_gate_m=gate,
        )
        route.selected = SelectedTrajectory(
            path=tmp_path / "episode0.npz",
            retrieval_distance=0.0,
            ee_pose=pose,
            gripper=np.asarray([1, 1, 1, 0], np.float32),
            translation_offset=np.zeros(3, np.float32),
            final_translation_offset=np.zeros(3, np.float32),
            alignment_index=3,
        )
        route.selected_task = "put_umbrella_in_umbrella_stand"
        route.cursor = 2
        return route

    far = np.asarray([0.176, 0.042, 1.296, 0, 0, 0, 1], np.float32)
    disabled, _ = build(0.0).target(far, 1.0, lookahead=8)
    enabled = build(0.015)
    waiting, waiting_index = enabled.target(far, 1.0, lookahead=8)
    closing, closing_index = enabled.target(pose[3], 1.0, lookahead=8)
    assert disabled[7] == 0.0
    assert waiting_index == closing_index == 3
    assert waiting[7] == 1.0
    assert closing[7] == 0.0


def test_put_preclose_gate_precedes_release_guard_and_compensation(tmp_path: Path):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_preclose_reach_gate_m = 0.015
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    route.put_grasp_transform_compensation = np.asarray(
        [-0.040815, -0.028306, -0.073352], np.float32
    )
    grasp_index = route.selected.alignment_index
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    assert release.size and grasp_index < int(release[0]) + 1
    grasp = route.selected.ee_pose[grasp_index].copy()
    grasp[:3] += route._offset_for_index(grasp_index)
    route.cursor = max(0, grasp_index - 1)
    far = grasp.copy()
    far[:3] += np.asarray([0.10, -0.08, 0.12], np.float32)
    waiting, waiting_index = route.target(
        far, 1.0, wrist_rgb=wrist, lookahead=32
    )
    assert waiting_index == grasp_index
    assert waiting[7] == 1.0
    assert not route.put_guard_compensation_logged
    closing, closing_index = route.target(
        grasp, 1.0, wrist_rgb=wrist, lookahead=32
    )
    assert closing_index == grasp_index
    assert closing[7] == 0.0
    assert not route.put_guard_compensation_logged


def test_put_first_open_at_insertion_is_compensated_before_release(tmp_path: Path):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    compensation = np.asarray([-0.040815, -0.028306, -0.073352], np.float32)
    route.put_grasp_transform_compensation = compensation
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    nominal = route.selected.ee_pose[insertion].copy()
    nominal[:3] += route._offset_for_index(insertion)
    requested_open = np.concatenate([nominal, [1.0]]).astype(np.float32)

    first = route._apply_put_release_guard(
        requested_open, insertion, nominal, 0.0, wrist, 4, 4
    )
    assert first[7] == 0.0
    assert route.put_guard_closed_observed
    assert route.put_guard_compensation_logged
    assert not route.put_guard_release_authorized
    assert float(np.linalg.norm(first[:3] - nominal[:3])) <= 0.00401
    assert np.isclose(first[2], nominal[2], atol=1e-7)
    assert float(np.linalg.norm(first[:2] - nominal[:2])) > 0.0

    corrected = nominal.copy()
    corrected[:3] += compensation
    current = nominal.copy()
    result = first
    for _ in range(40):
        result = route._apply_put_release_guard(
            requested_open, insertion, current, 0.0, wrist, 4, 4
        )
        assert np.isfinite(result).all()
        if result[7] == 1.0:
            break
        current = result[:7].copy()
    assert np.allclose(current[:3], corrected[:3], atol=0.00401)
    assert result[7] == 1.0
    assert route.put_guard_release_authorized


def test_put_visual_release_alignment_runs_without_manual_compensation(tmp_path: Path):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    route.put_release_visual_alignment = True
    stats = route._task_umbrella_release_stats(route.selected_task)
    train_offset = np.asarray([-0.0021, 0.0127, 0.0919], np.float32)
    route._umbrella_release_statistics[route.selected_task] = replace(
        stats,
        handle_to_stand_offset=train_offset,
        handle_to_stand_scale=np.asarray([0.005, 0.005, 0.008], np.float32),
        handle_episodes=24,
    )
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    current = route.selected.ee_pose[insertion].copy()
    current[:3] += route._offset_for_index(insertion)
    current[2] = 1.02
    live_handle = np.asarray(
        [current[0] + 0.006, current[1] - 0.004, 1.0], np.float32
    )
    route.put_initial_stand = live_handle - train_offset + np.asarray(
        [0.005, -0.003, 0.0], np.float32
    )
    front = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    front[50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[50:57, 59:63] = live_handle
    requested_open = np.concatenate([current, [1.0]]).astype(np.float32)
    guarded = route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    np.testing.assert_allclose(
        route.put_visual_insertion_xy,
        current[:2] + np.asarray([0.005, -0.003], np.float32),
        atol=1e-6,
    )
    assert route.put_visual_insertion_z is not None
    assert guarded[7] == 0.0
    assert not route.put_guard_compensation_logged


def test_put_visual_release_alignment_uses_live_handle_and_train_offset(
    tmp_path: Path, monkeypatch
):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    route.put_release_visual_alignment = True
    route.put_release_route_handle_geometry = True
    route.put_grasp_transform_compensation = np.asarray(
        [-0.040815, -0.028306, -0.073352], np.float32
    )
    stats = route._task_umbrella_release_stats(route.selected_task)
    train_offset = np.asarray([-0.0021, 0.0127, 0.0919], np.float32)
    route._umbrella_release_statistics[route.selected_task] = replace(
        stats,
        handle_to_stand_offset=train_offset,
        handle_to_stand_scale=np.asarray([0.005, 0.005, 0.008], np.float32),
        handle_episodes=24,
    )
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    nominal = route.selected.ee_pose[insertion].copy()
    nominal[:3] += route._offset_for_index(insertion)
    # Phase298 train-heldout observation: use only ordinary EE/front RGB-D
    # values, never simulator object state.
    current = nominal.copy()
    current[:3] = np.asarray([-0.0273119, 0.1358623, 1.066], np.float32)
    live_handle = np.asarray([-0.0324283, 0.1176999, 1.0466783], np.float32)
    desired_handle = np.asarray([0.0092209, 0.1465108, 1.0358095], np.float32)
    route_specific_offset = train_offset + np.asarray(
        [0.006, -0.004, 0.003], np.float32
    )
    route._selected_put_handle_to_stand_offset = lambda: route_specific_offset
    route.put_initial_stand = desired_handle - train_offset
    front = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    front[50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[50:57, 59:63] = live_handle
    requested_open = np.concatenate([nominal, [1.0]]).astype(np.float32)
    first = route._apply_put_release_guard(
        requested_open,
        insertion,
        current,
        0.0,
        wrist,
        4,
        4,
        front,
        points,
    )
    route_desired_handle = route.put_initial_stand + route_specific_offset
    expected_ee_xy = current[:2] + route_desired_handle[:2] - live_handle[:2]
    expected_ee_z = float(current[2] + route_desired_handle[2] - live_handle[2])
    np.testing.assert_allclose(route.put_visual_insertion_xy, expected_ee_xy, atol=1e-6)
    assert np.isclose(route.put_visual_insertion_z, expected_ee_z, atol=1e-6)
    assert np.isclose(expected_ee_z, 1.0581312, atol=1e-6)
    assert route.put_visual_alignment_rejection is None
    assert first[7] == 0.0
    # XY is completed before any visual-Z descent.
    assert np.isclose(first[2], current[2], atol=1e-7)
    assert float(np.linalg.norm(first[:2] - current[:2])) <= 0.00401

    # An explicit bounded depth is applied only after the same live RGB-D
    # alignment, allowing the held object to seat before the release gate.
    route.put_visual_insertion_xy = None
    route.put_visual_insertion_z = None
    route.put_visual_insertion_depth_m = 0.012
    route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    assert np.isclose(
        route.put_visual_insertion_z, expected_ee_z - 0.012, atol=1e-6
    )
    route.put_visual_insertion_depth_m = 0.0

    # When a stable carried-endpoint memory is available, it owns XY while
    # live handle geometry still supplies Z.  This avoids overwriting the
    # observed shaft-end correction with a grasp-point correction.
    route.put_visual_insertion_xy = None
    route.put_visual_insertion_z = None
    route.put_carry_tip_memory = True
    route.put_carry_tip_servo_xy = current[:2] + np.asarray([0.005, -0.006], np.float32)
    carry_guarded = route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    assert route.put_visual_insertion_xy is None
    assert route.put_visual_insertion_z is not None
    assert float(np.linalg.norm(carry_guarded[:2] - current[:2])) <= 0.00401
    assert carry_guarded[1] < current[1]
    route.put_carry_tip_memory = False
    route.put_carry_tip_servo_xy = None

    route.put_visual_insertion_xy = None
    route.put_visual_insertion_z = None
    route.put_direct_tip_alignment = True
    live_tip = np.asarray([0.11, -0.09, 1.08], np.float32)
    desired_tip = live_tip + np.asarray([0.006, -0.007, 0.0], np.float32)
    route._umbrella_release_statistics[route.selected_task] = replace(
        route._umbrella_release_statistics[route.selected_task],
        carry_tip_to_stand_offset=desired_tip - route.put_initial_stand,
        carry_tip_to_stand_scale=np.asarray([0.01, 0.01, 0.01], np.float32),
        carry_tip_episodes=24,
    )
    monkeypatch.setattr(
        "sparseroute_wam.models.rlbench_trajectory_route.umbrella_tip_rgbd_point",
        lambda *_args, **_kwargs: live_tip,
    )
    route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    np.testing.assert_allclose(
        route.put_visual_insertion_xy,
        current[:2] + np.asarray([0.006, -0.007], np.float32),
        atol=1e-6,
    )
    assert np.isclose(
        route.put_visual_insertion_z,
        route._umbrella_release_statistics[route.selected_task].release_z_median,
        atol=1e-7,
    )
    route.put_visual_insertion_z = None
    route.put_release_drop_height_m = 0.05
    route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    assert np.isclose(
        route.put_visual_insertion_z,
        route._umbrella_release_statistics[route.selected_task].release_z_median
        + 0.05,
        atol=1e-7,
    )
    route.put_visual_insertion_xy = None
    route.put_visual_insertion_z = None
    route.put_release_drop_xy_offset = np.asarray([0.01, -0.02], np.float32)
    route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    np.testing.assert_allclose(
        route.put_visual_insertion_xy,
        current[:2] + np.asarray([0.016, -0.027], np.float32),
        atol=1e-6,
    )
    near_xy = current.copy()
    near_xy[:2] = route.put_visual_insertion_xy + np.asarray(
        [0.0002, -0.0002], np.float32
    )
    near_xy[2] = route.put_visual_insertion_z - 0.005
    height_recovery = route._apply_put_release_guard(
        requested_open, insertion, near_xy, 0.0, wrist, 4, 4, front, points
    )
    assert height_recovery[2] > near_xy[2]
    np.testing.assert_allclose(height_recovery[:2], near_xy[:2], atol=1e-7)
    route.put_release_drop_height_m = 0.0
    route.put_release_drop_xy_offset = np.zeros(2, np.float32)
    route.put_direct_tip_alignment = False

    # A visually detected handle that would demand a 30 cm correction is OOD:
    # retain the finite v13 insertion target rather than applying it.
    route.put_visual_insertion_xy = None
    route.put_visual_insertion_z = None
    route.put_initial_stand = live_handle + np.asarray([0.30, 0.0, 0.0], np.float32) - train_offset
    fallback = route._apply_put_release_guard(
        requested_open,
        insertion,
        current,
        0.0,
        wrist,
        4,
        4,
        front,
        points,
    )
    assert route.put_visual_insertion_xy is None
    assert route.put_visual_alignment_rejection == "live_geometry_ood"
    assert np.isfinite(fallback).all()
    assert fallback[7] == 0.0

    # Reacquire an in-distribution visual target.  Once XY and the shallower
    # visual Z are reached and stable, the existing guarded non-zero release is
    # authorized instead of descending toward v13's blocked fixed height.
    route.put_initial_stand = desired_handle - train_offset
    route.put_guard_last_pose = None
    route.put_guard_stable_count = 0
    route.put_guard_release_authorized = False
    route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    reached = current.copy()
    reached[:2] = expected_ee_xy
    reached[2] = expected_ee_z
    for _ in range(route.put_guard_stable_steps + 2):
        released = route._apply_put_release_guard(
            requested_open, insertion, reached, 0.0, wrist, 4, 4, front, points
        )
        if released[7] == 1.0:
            break
    assert released[7] == 1.0
    assert route.put_guard_release_authorized


def test_put_visual_height_only_preserves_v13_xy_and_uses_dynamic_z(tmp_path: Path):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    route.put_release_visual_height_only = True
    route.put_grasp_transform_compensation = np.asarray(
        [-0.040815, -0.028306, -0.073352], np.float32
    )
    stats = route._task_umbrella_release_stats(route.selected_task)
    train_offset = np.asarray([-0.0021, 0.0127, 0.0919], np.float32)
    route._umbrella_release_statistics[route.selected_task] = replace(
        stats,
        handle_to_stand_offset=train_offset,
        handle_to_stand_scale=np.asarray([0.005, 0.005, 0.008], np.float32),
        handle_episodes=23,
    )
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    v13_target = route.selected.ee_pose[insertion].copy()
    v13_target[:3] += route._offset_for_index(insertion)
    v13_target[:3] += route.put_grasp_transform_compensation
    current = v13_target.copy()
    current[2] = 1.0698
    live_handle = np.asarray(
        [v13_target[0] + 0.01, v13_target[1] - 0.01, 1.0466783], np.float32
    )
    desired_z = 1.0358095
    route.put_initial_stand = np.asarray(
        [v13_target[0] + 0.20, v13_target[1] - 0.20, desired_z], np.float32
    ) - train_offset
    front = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    front[50:57, 59:63] = np.asarray([44, 31, 27], dtype=np.uint8)
    points[50:57, 59:63] = live_handle
    requested_open = np.concatenate([v13_target, [1.0]]).astype(np.float32)
    guarded = route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    expected_z = float(current[2] + desired_z - live_handle[2])
    assert route.put_visual_insertion_xy is None
    assert np.isclose(route.put_visual_insertion_z, expected_z, atol=1e-6)
    assert np.isclose(expected_z, 1.0589312, atol=1e-6)
    np.testing.assert_allclose(guarded[:2], v13_target[:2], atol=1e-7)
    assert guarded[2] < current[2]
    assert guarded[2] > expected_z

    # Height-only still fails closed when the live Z correction exceeds its
    # train-robust bound, without ever changing the v13 XY endpoint.
    route.put_visual_insertion_z = None
    route.put_initial_stand[2] += 0.10
    fallback = route._apply_put_release_guard(
        requested_open, insertion, current, 0.0, wrist, 4, 4, front, points
    )
    assert route.put_visual_insertion_z is None
    assert route.put_visual_alignment_rejection == "live_geometry_ood"
    np.testing.assert_allclose(fallback[:2], v13_target[:2], atol=1e-7)
    assert np.isfinite(fallback).all()
    assert fallback[7] == 0.0


def test_put_online_tip_probe_calibrates_servo_fails_back_and_resets(
    tmp_path: Path, capsys
):
    route, _ = _put_guard_route(tmp_path)
    assert route.selected is not None
    route.put_online_tip_servo = True
    stats = route._task_umbrella_release_stats(route.selected_task)
    stats = replace(
        stats,
        tip_to_stand_pixel=np.asarray([1.0, -7.0], np.float32),
        tip_to_stand_pixel_scale=np.asarray([1.4826, 1.4826], np.float32),
        tip_episodes=61,
    )
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    base = route.selected.ee_pose[-1].copy()
    # Reproduce the live contradiction: release interception begins exactly at
    # the compensated insertion Z, not already 25 mm above it.
    base[:3] = np.asarray([0.0, 0.0, 1.00], np.float32)

    def tip_image(du: int = 0, dv: int = 0) -> np.ndarray:
        image = np.full((128, 128, 3), 180, np.uint8)
        # A 2x5 vertical component has lower tip [60+du, 54+dv].
        image[50 + dv : 55 + dv, 60 + du : 62 + du] = [44, 31, 27]
        return image

    def tip_points(du: int = 0, dv: int = 0) -> np.ndarray:
        points = np.full((128, 128, 3), np.nan, np.float32)
        points[50 + dv : 55 + dv, 60 + du : 62 + du] = [0.0, 0.0, 1.0]
        return points

    first = route._maybe_put_tip_probe(base, tip_image(), tip_points(), 1.00, stats)
    assert first is not None and first[7] == 0.0
    assert np.isclose(first[2], 1.004, atol=1e-7)
    assert route.put_tip_probe_stage == 0
    previous = base
    while route.put_tip_probe_stage == 0:
        assert float(np.linalg.norm(first[:3] - previous[:3])) <= 0.00401
        previous = first[:7].copy()
        first = route._maybe_put_tip_probe(
            previous, tip_image(), tip_points(), 1.00, stats
        )
    assert np.isclose(route.put_tip_probe_base_pose[2], 1.025, atol=1e-7)
    assert route.put_tip_probe_stage == 1
    # Phase317 planner residual: 0.35 mm must hold for one extra observation,
    # then advance while recording the actual (not nominal) achieved pose.
    near = first[:7].copy()
    near[0] -= 0.00035
    held = route._maybe_put_tip_probe(
        near, tip_image(2, 0), tip_points(2, 0), 1.00, stats
    )
    assert route.put_tip_probe_stage == 1
    np.testing.assert_allclose(held[:3], first[:3], atol=1e-7)
    returned = route._maybe_put_tip_probe(
        near, tip_image(2, 0), tip_points(2, 0), 1.00, stats
    )
    assert route.put_tip_probe_stage == 2
    offsets = [(0, 0), (-2, 0), (0, 0),
               (0, 2), (0, 0), (0, -2), (0, 0)]
    for du, dv in offsets:
        pose = returned[:7].copy()
        returned = route._maybe_put_tip_probe(
            pose, tip_image(du, dv), tip_points(du, dv), 1.00, stats
        )
    assert returned is None
    assert route.put_tip_probe_stage == 99
    assert not route.put_tip_probe_failed
    np.testing.assert_allclose(route.put_tip_servo_xy, [0.002, -0.002], atol=2e-4)

    # Collinear X/Y pixel responses produce a singular Jacobian and must never
    # create a servo correction.
    route.reset()
    route.put_online_tip_servo = True
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    returned = route._maybe_put_tip_probe(base, tip_image(), tip_points(), 1.00, stats)
    while route.put_tip_probe_stage == 0:
        returned = route._maybe_put_tip_probe(
            returned[:7], tip_image(), tip_points(), 1.00, stats
        )
    collinear = [(2, 0), (0, 0), (-2, 0), (0, 0),
                 (2, 0), (0, 0), (-2, 0), (0, 0)]
    for du, dv in collinear:
        pose = returned[:7].copy()
        returned = route._maybe_put_tip_probe(
            pose, tip_image(du, dv), tip_points(du, dv), 1.00, stats
        )
    assert returned is None
    assert route.put_tip_probe_failed
    assert route.put_tip_servo_xy is None

    # A static brown background component remains perfectly visible through
    # every commanded probe but has zero bidirectional response, so it cannot
    # masquerade as a held umbrella when RGB-D is occluded.
    route.reset()
    route.put_online_tip_servo = True
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    returned = route._maybe_put_tip_probe(base, tip_image(), None, 1.00, stats)
    for _ in range(32):
        if route.put_tip_probe_stage == 99:
            break
        returned = route._maybe_put_tip_probe(
            returned[:7], tip_image(), None, 1.00, stats
        )
    assert route.put_tip_probe_stage == 99
    assert route.put_tip_probe_failed
    assert route.put_tip_servo_xy is None
    diagnostics = capsys.readouterr().out
    for field in (
        "feature=", "J=", "singular=", "condition=", "x_span=", "y_span=",
        "x_cos=", "y_cos=", "return_error=", "pixel_error=",
        "target_in_distribution=", "correction=", "gates=",
    ):
        assert field in diagnostics

    # A missing observation fails closed and commands a return to base before
    # disabling the probe.  reset() must clear every per-episode probe state.
    route.reset()
    route.put_online_tip_servo = True
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    move = route._maybe_put_tip_probe(base, tip_image(), tip_points(), 1.00, stats)
    away = route.put_tip_probe_base_pose.copy()
    for _ in range(4):
        back = route._maybe_put_tip_probe(away, None, None, 1.00, stats)
    assert route.put_tip_probe_failed
    np.testing.assert_allclose(back[:7], away, atol=1e-7)
    assert back[7] == 0.0
    assert route._maybe_put_tip_probe(away, tip_image(), tip_points(), 1.00, stats) is None
    assert route.put_tip_probe_stage == 99
    route.reset()
    assert route.put_tip_probe_stage == -1
    assert route.put_tip_probe_base_pose is None
    assert route.put_tip_servo_xy is None
    assert not route.put_tip_probe_failed


def test_put_release_interception_lifts_probe_when_current_equals_safe_z(
    tmp_path: Path, capsys
):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_online_tip_servo = True
    route.put_release_matched_geometry = True
    route.put_release_geometry_active = True
    route.put_grasp_transform_compensation = np.asarray(
        [-0.040815, -0.028306, -0.073352], np.float32
    )
    stats = route._task_umbrella_release_stats(route.selected_task)
    route._umbrella_release_statistics[route.selected_task] = replace(
        stats,
        tip_to_stand_pixel=np.asarray([0.0, -6.0], np.float32),
        tip_to_stand_pixel_scale=np.asarray([1.4826, 1.4826], np.float32),
        tip_episodes=61,
    )
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    safe = route.selected.ee_pose[insertion].copy()
    safe[:3] += route._offset_for_index(insertion)
    safe[:3] += route.put_grasp_transform_compensation
    front = np.full((128, 128, 3), 180, np.uint8)
    front[50:55, 60:62] = [44, 31, 27]
    points = np.full((128, 128, 3), np.nan, np.float32)
    handle = safe[:3].copy()
    handle[2] = np.clip(handle[2], 0.95, 1.03)
    points[50:55, 60:62] = handle
    requested_open = np.concatenate([safe, [1.0]]).astype(np.float32)
    lifted = route._apply_put_release_guard(
        requested_open, insertion, safe, 0.0, wrist, 4, 4, front, points
    )
    assert route.put_tip_probe_stage == 0
    assert not route.put_tip_probe_failed
    assert lifted[7] == 0.0
    np.testing.assert_allclose(lifted[:2], safe[:2], atol=1e-7)
    assert np.isclose(lifted[2] - safe[2], 0.004, atol=1e-7)
    entry = capsys.readouterr().out
    assert entry.count("put online tip probe entered") == 1
    assert "gripper_closed=True" in entry


def test_put_tip_probe_centroid_fallback_has_separate_stats_and_rejection_log(
    tmp_path: Path, capsys
):
    route, _ = _put_guard_route(tmp_path)
    assert route.selected is not None
    route.put_online_tip_servo = True
    stats = replace(
        route._task_umbrella_release_stats(route.selected_task),
        tip_to_stand_pixel=np.full(2, np.nan, np.float32),
        tip_to_stand_pixel_scale=np.full(2, np.nan, np.float32),
        tip_episodes=0,
        centroid_to_stand_pixel=np.asarray([0.0, -7.0], np.float32),
        centroid_to_stand_pixel_scale=np.asarray([2.9652, 1.4826], np.float32),
        centroid_episodes=70,
    )
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    current = route.selected.ee_pose[-1].copy()
    current[:3] = [0.0, 0.0, 1.0]
    # This relaxed brown component is outside the strict tip red bound (>70),
    # yet has its own train-calibrated centroid target and a nearby RGB-D point.
    def centroid_image(du: int = 0, dv: int = 0) -> np.ndarray:
        image = np.full((128, 128, 3), 180, np.uint8)
        image[50 + dv : 55 + dv, 60 + du : 62 + du] = [75, 55, 50]
        return image

    image = centroid_image()
    points = np.full((128, 128, 3), np.nan, np.float32)
    both_stats = replace(
        stats,
        tip_to_stand_pixel=np.asarray([0.0, -6.0], np.float32),
        tip_to_stand_pixel_scale=np.asarray([1.4826, 1.4826], np.float32),
        tip_episodes=61,
    )
    strict = np.full((128, 128, 3), 180, np.uint8)
    strict[50:55, 60:62] = [44, 31, 27]
    route._maybe_put_tip_probe(current, strict, None, 1.0, both_stats)
    assert route.put_tip_probe_feature == "tip"
    route._maybe_put_tip_probe(
        route.put_tip_probe_base_pose.copy(), image, None, 1.0, both_stats
    )
    assert route.put_tip_probe_feature == "centroid"
    assert route.put_tip_probe_stage == 0
    assert route.put_tip_probe_pixels == []
    switch_log = capsys.readouterr().out
    assert "feature selected feature=tip" in switch_log
    assert "feature=centroid reason=tip_dropout" in switch_log

    route.reset()
    route.put_online_tip_servo = True
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    # Deliberately leave depth unavailable: v22 must let reversible 2D motion
    # consistency establish attachment instead of permanently rejecting here.
    target = route._maybe_put_tip_probe(current, image, points, 1.0, stats)
    assert target is not None and target[7] == 0.0
    assert route.put_tip_probe_feature == "centroid"
    assert not route.put_tip_probe_failed
    while route.put_tip_probe_stage == 0:
        target = route._maybe_put_tip_probe(
            target[:7], centroid_image(), None, 1.0, stats
        )
    for du, dv in [(2, 0), (0, 0), (-2, 0), (0, 0),
                   (0, 2), (0, 0), (0, -2), (0, 0)]:
        target = route._maybe_put_tip_probe(
            target[:7], centroid_image(du, dv), None, 1.0, stats
        )
    assert target is None
    assert route.put_tip_probe_stage == 99
    assert not route.put_tip_probe_failed
    assert route.put_tip_servo_xy is not None

    route.reset()
    route.put_online_tip_servo = True
    route.put_initial_stand_pixel = np.asarray([60.0, 60.0], np.float32)
    blank = np.full((128, 128, 3), 180, np.uint8)
    assert route._maybe_put_tip_probe(current, blank, points, 1.0, stats) is None
    output = capsys.readouterr().out
    assert "feature selected feature=centroid" in output
    assert output.count("reason=no_brown_2d_feature") == 1
    assert route.put_tip_probe_stage == 99


def test_put_carry_tip_memory_uses_ee_local_rotation_and_rejects_instability(
    tmp_path: Path
):
    route, _ = _put_guard_route(tmp_path)
    assert route.selected is not None
    route.put_carry_tip_memory = True
    pose = route.selected.ee_pose[-1].copy()
    pose[:3] = [0.0, 0.0, 1.20]
    pose[3:7] = [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    image = np.full((128, 128, 3), 180, np.uint8)
    image[50:55, 60:62] = [44, 31, 27]
    points = np.full((128, 128, 3), np.nan, np.float32)
    # A local +X tip rotates to world +Y under this 90-degree yaw.
    points[50:55, 60:62] = [0.0, 0.01, 1.20]
    for _ in range(6):
        route._observe_put_carry_tip(pose, 0.0, image, points)
    assert len(route.put_carry_tip_local_samples) == 6
    np.testing.assert_allclose(
        np.median(route.put_carry_tip_local_samples, axis=0),
        [0.01, 0.0, 0.0], atol=1e-5,
    )
    stats = replace(
        route._task_umbrella_release_stats(route.selected_task),
        carry_tip_to_stand_offset=np.asarray([0.01, 0.005, 0.40], np.float32),
        carry_tip_to_stand_scale=np.asarray([0.005, 0.005, 0.008], np.float32),
        carry_tip_episodes=40,
    )
    route.put_initial_stand = np.asarray([0.0, 0.0, 0.80], np.float32)
    assert route._finalize_put_carry_tip_servo(pose, stats)
    np.testing.assert_allclose(route.put_carry_tip_servo_xy, [0.01, -0.005], atol=1e-5)

    # A 35 mm correction is valid when it remains inside the robust spread of
    # the training-only endpoint geometry; a fixed 30 mm norm gate rejected
    # this observed regime despite a low standardized score.
    route.put_carry_tip_servo_xy = None
    route.put_carry_tip_rejection = None
    stats = replace(
        stats,
        carry_tip_to_stand_scale=np.asarray([0.020, 0.020, 0.008], np.float32),
    )
    route.put_initial_stand = np.asarray([0.018, -0.016, 0.80], np.float32)
    assert route._finalize_put_carry_tip_servo(pose, stats)
    np.testing.assert_allclose(route.put_carry_tip_servo_xy, [0.028, -0.021], atol=1e-5)

    route.put_carry_tip_servo_xy = None
    route.put_carry_tip_rejection = None
    route.put_carry_tip_logged = False
    route.put_carry_tip_local_samples = [
        np.asarray([0.003, 0.0, 0.0], np.float32),
        np.asarray([0.037, 0.0, 0.0], np.float32),
        np.asarray([0.003, 0.02, 0.0], np.float32),
        np.asarray([0.037, -0.02, 0.0], np.float32),
        np.asarray([0.02, 0.0, 0.02], np.float32),
    ]
    assert not route._finalize_put_carry_tip_servo(pose, stats)
    assert route.put_carry_tip_rejection == "unstable_carry_tip_memory"
    assert route.put_carry_tip_servo_xy is None


def test_slide_pull_extension_follows_demonstrated_closed_motion(tmp_path: Path):
    task_root = tmp_path / "slide_cabinet_open" / "variation1"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (40, 30, 20))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("slide_cabinet_open",), grid_size=8, slide_pull_extension_m=0.015
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    selected = route.select("slide_cabinet_open", image, image)
    np.testing.assert_allclose(
        selected.final_translation_offset,
        np.asarray([0.015, 0.0, 0.0], np.float32),
        atol=1e-6,
    )


def test_route_uses_only_train_indices_and_advances_monotonically(tmp_path):
    task_root = tmp_path / "pick_and_lift" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 0, 0))
    _episode(task_root / "episode80.npz", (0, 255, 0))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("pick_and_lift",), max_train_episode_index=79, grid_size=8
    )
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (0, 255, 0)
    selected = route.select("pick_and_lift", query, np.flip(query, axis=1))
    assert selected.path.name == "episode0.npz"
    pose = np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    _, first = route.target(pose, 1.0, lookahead=1)
    _, second = route.target(pose, 1.0, lookahead=1)
    assert second > first


def test_slide_pose_gated_cursor_does_not_outrun_stationary_ee(tmp_path):
    task_root = tmp_path / "slide_cabinet_open" / "variation1"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode52.npz", (40, 30, 20))
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        max_train_episode_index=63,
        grid_size=8,
        slide_pose_gated_forward_route_indices=(52,),
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    selected = route.select("slide_cabinet_open", image, image)
    stationary = selected.ee_pose[0].copy()
    _, first = route.target(stationary, 1.0, lookahead=1)
    _, second = route.target(stationary, 1.0, lookahead=1)
    assert second == first


def test_slide_pose_gated_cursor_uses_one_frame_target_stride(tmp_path):
    task_root = tmp_path / "slide_cabinet_open" / "variation1"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode52.npz", (40, 30, 20))
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        max_train_episode_index=63,
        grid_size=8,
        slide_pose_gated_forward_route_indices=(52,),
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    selected = route.select("slide_cabinet_open", image, image)
    _, target_index = route.target(selected.ee_pose[0], 1.0, lookahead=4)
    assert target_index == 1


def test_generic_route_rank_selects_next_observation_candidate(tmp_path):
    task_root = tmp_path / "close_box" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    wrist = np.flip(query, axis=1)
    nearest = RLBenchTrajectoryRoute(tmp_path, ("close_box",), grid_size=8)
    alternate = RLBenchTrajectoryRoute(
        tmp_path, ("close_box",), grid_size=8, route_rank=1
    )
    assert nearest.select("close_box", query, wrist).path.name == "episode0.npz"
    assert alternate.select("close_box", query, wrist).path.name == "episode1.npz"


def test_slide_forced_route_can_be_gated_by_initial_retrieval(tmp_path):
    task_root = tmp_path / "slide_cabinet_open" / "variation1"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode9.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    wrist = np.flip(query, axis=1)
    gated = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        grid_size=8,
        slide_forced_route_index=9,
        slide_forced_route_initial_route_indices=(0,),
        slide_temporal_static_alignment_route_indices=(9,),
        slide_observed_release_route_indices=(9,),
        slide_scene_yaw_route_indices=(9,),
    )
    unmasked = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        grid_size=8,
        slide_forced_route_index=9,
        slide_forced_route_initial_route_indices=(1,),
    )

    assert gated.select("slide_cabinet_open", query, wrist).path.name == "episode9.npz"
    assert gated.slide_forced_route_applied
    assert gated._slide_temporal_static_alignment_active(gated.selected.path)
    assert gated._slide_observed_release_active(gated.selected.path)
    assert gated._slide_scene_yaw_active(gated.selected.path)
    assert unmasked.select("slide_cabinet_open", query, wrist).path.name == "episode0.npz"

    natural_query = np.zeros((12, 12, 3), dtype=np.uint8)
    natural_query[2:8, 3:9] = (20, 255, 20)
    natural = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        grid_size=8,
        slide_forced_route_index=9,
        slide_forced_route_initial_route_indices=(0,),
        slide_temporal_static_alignment_route_indices=(9,),
        slide_observed_release_route_indices=(9,),
        slide_scene_yaw_route_indices=(9,),
    )
    selected = natural.select(
        "slide_cabinet_open", natural_query, np.flip(natural_query, axis=1)
    )
    assert selected.path.name == "episode9.npz"
    assert not natural.slide_forced_route_applied
    assert not natural._slide_temporal_static_alignment_active(selected.path)
    assert not natural._slide_observed_release_active(selected.path)
    assert not natural._slide_scene_yaw_active(selected.path)


def test_close_microwave_sparse_rank2_gate_changes_only_masked_route(tmp_path):
    task_root = tmp_path / "close_microwave" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (220, 35, 20))
    _episode(task_root / "episode2.npz", (180, 50, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    wrist = np.flip(query, axis=1)
    baseline = RLBenchTrajectoryRoute(
        tmp_path, ("close_microwave",), grid_size=8
    )
    sparse = RLBenchTrajectoryRoute(
        tmp_path,
        ("close_microwave",),
        grid_size=8,
        close_microwave_rank2_initial_route_indices=(0,),
    )
    unmasked = RLBenchTrajectoryRoute(
        tmp_path,
        ("close_microwave",),
        grid_size=8,
        close_microwave_rank2_initial_route_indices=(1,),
    )

    assert baseline.select("close_microwave", query, wrist).path.name == "episode0.npz"
    assert sparse.select("close_microwave", query, wrist).path.name == "episode2.npz"
    assert unmasked.select("close_microwave", query, wrist).path.name == "episode0.npz"


def test_open_microwave_sparse_rank2_gate_changes_only_masked_route(tmp_path):
    task_root = tmp_path / "open_microwave" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (220, 35, 20))
    _episode(task_root / "episode2.npz", (180, 50, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    wrist = np.flip(query, axis=1)
    baseline = RLBenchTrajectoryRoute(tmp_path, ("open_microwave",), grid_size=8)
    sparse = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_microwave",),
        grid_size=8,
        open_microwave_rank2_initial_route_indices=(0,),
    )
    unmasked = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_microwave",),
        grid_size=8,
        open_microwave_rank2_initial_route_indices=(1,),
    )

    assert baseline.select("open_microwave", query, wrist).path.name == "episode0.npz"
    assert sparse.select("open_microwave", query, wrist).path.name == "episode2.npz"
    assert unmasked.select("open_microwave", query, wrist).path.name == "episode0.npz"


def test_unplug_sparse_rank1_gate_changes_only_masked_route(tmp_path):
    task_root = tmp_path / "unplug_charger" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (220, 35, 20))
    _episode(task_root / "episode2.npz", (180, 50, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    wrist = np.flip(query, axis=1)
    baseline = RLBenchTrajectoryRoute(tmp_path, ("unplug_charger",), grid_size=8)
    sparse = RLBenchTrajectoryRoute(
        tmp_path,
        ("unplug_charger",),
        grid_size=8,
        unplug_rank1_initial_route_indices=(0,),
    )
    unmasked = RLBenchTrajectoryRoute(
        tmp_path,
        ("unplug_charger",),
        grid_size=8,
        unplug_rank1_initial_route_indices=(1,),
    )

    assert baseline.select("unplug_charger", query, wrist).path.name == "episode0.npz"
    assert sparse.select("unplug_charger", query, wrist).path.name == "episode1.npz"
    assert unmasked.select("unplug_charger", query, wrist).path.name == "episode0.npz"


def test_unplug_geometry_selects_train_route_and_aligns_grasp(tmp_path):
    task_root = tmp_path / "unplug_charger" / "variation0"
    task_root.mkdir(parents=True)
    for index in range(5):
        _episode(
            task_root / f"episode{index}.npz",
            (20 + index * 20, 40, 80),
            pose_z=0.973,
        )
    # This intentionally attractive held-out file must never enter the route cache.
    _episode(task_root / "episode80.npz", (255, 255, 255), pose_z=0.973)
    route = RLBenchTrajectoryRoute(
        tmp_path, ("unplug_charger",), max_train_episode_index=89, grid_size=8
    )
    wrist = np.full((16, 16, 3), 180, dtype=np.uint8)
    wrist[5:8, 7:12] = 10
    wrist_points = np.full((16, 16, 3), np.nan, dtype=np.float32)
    wrist_points[5:8, 7:12] = np.asarray(
        [0.25, -0.10, 0.981], dtype=np.float32
    )
    center, axis, pixel_center, _ = unplug_charger_measurement(wrist, wrist_points)
    base = np.concatenate([center[:2], axis, pixel_center / 16.0])
    train_features = np.stack(
        [
            base + np.asarray(delta, dtype=np.float32)
            for delta in (
                (-0.04, -0.03, -0.20, 0.15, -0.10, -0.05),
                (-0.02, 0.02, -0.10, 0.08, -0.05, 0.03),
                (0, 0, 0, 0, 0, 0),
                (0.03, -0.02, 0.12, -0.06, 0.04, -0.02),
                (0.05, 0.04, 0.22, -0.12, 0.08, 0.06),
            )
        ]
    )
    offsets = np.asarray(
        [
            [-0.030, -0.020, -0.0075],
            [-0.031, -0.019, -0.0077],
            [-0.032, -0.018, -0.0079],
            [-0.033, -0.017, -0.0076],
            [-0.034, -0.016, -0.0078],
        ],
        dtype=np.float32,
    )
    route._unplug_training["unplug_charger"] = (
        train_features,
        offsets,
        np.arange(5, dtype=np.int64),
    )
    route._unplug_center_z["unplug_charger"] = np.full(5, 0.981, np.float32)
    route._unplug_contact_quaternions["unplug_charger"] = np.tile(
        np.asarray([[0, 0, 0, 1]], dtype=np.float32), (5, 1)
    )
    front = np.full((16, 16, 3), 180, dtype=np.uint8)
    selected = route.select(
        "unplug_charger", front, wrist, wrist_points=wrist_points
    )
    assert selected.path.name == "episode2.npz"
    assert selected.path.name != "episode80.npz"
    assert route.unplug_alignment_active
    assert route.unplug_alignment_rejection is None
    expected_offset, _ = unplug_orientation_conditioned_grasp_offset(
        train_features[:, :2],
        route._unplug_contact_quaternions["unplug_charger"],
        offsets,
        center[:2],
        np.asarray([0, 0, 0, 1], dtype=np.float32),
        neighbors=2,
    )
    expected_grasp = center + expected_offset
    np.testing.assert_allclose(
        selected.translation_offset,
        expected_grasp - selected.ee_pose[selected.alignment_index, :3],
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        selected.final_translation_offset, selected.translation_offset
    )
    aligned_pull = (
        selected.ee_pose[-1, :3]
        + selected.final_translation_offset
        - selected.ee_pose[selected.alignment_index, :3]
        - selected.translation_offset
    )
    demonstrated_pull = (
        selected.ee_pose[-1, :3]
        - selected.ee_pose[selected.alignment_index, :3]
    )
    np.testing.assert_allclose(aligned_pull, demonstrated_pull, atol=1e-7)

    sparse = RLBenchTrajectoryRoute(
        tmp_path,
        ("unplug_charger",),
        max_train_episode_index=89,
        grid_size=8,
        unplug_low_distance_rank3_threshold=1.0,
    )
    sparse._unplug_training["unplug_charger"] = (
        train_features,
        offsets,
        np.arange(5, dtype=np.int64),
    )
    sparse._unplug_center_z["unplug_charger"] = np.full(5, 0.981, np.float32)
    sparse._unplug_contact_quaternions["unplug_charger"] = np.tile(
        np.asarray([[0, 0, 0, 1]], dtype=np.float32), (5, 1)
    )
    sparse_selected = sparse.select(
        "unplug_charger", front, wrist, wrist_points=wrist_points
    )
    feature_mean = train_features.mean(axis=0)
    feature_scale = np.maximum(train_features.std(axis=0), 1e-4)
    group_weights = np.asarray([1, 1, 2, 2, 1, 1], np.float32)
    geometry_distance = np.linalg.norm(
        ((train_features - base[None]) / feature_scale[None])
        * group_weights[None],
        axis=1,
    )
    expected_rank3 = int(np.argsort(geometry_distance)[3])
    assert sparse_selected.path.name == f"episode{expected_rank3}.npz"


def test_unplug_low_distance_rank3_gate_is_default_off_and_validated(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("unplug_charger",))
    assert route.unplug_low_distance_rank3_threshold == 0.0
    with pytest.raises(ValueError, match="rank-3 threshold"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("unplug_charger",),
            unplug_low_distance_rank3_threshold=-0.01,
        )


def test_unplug_geometry_ood_falls_back_without_translation(tmp_path):
    task_root = tmp_path / "unplug_charger" / "variation0"
    task_root.mkdir(parents=True)
    for index in range(4):
        _episode(task_root / f"episode{index}.npz", (20 + index * 20, 40, 80))
    route = RLBenchTrajectoryRoute(tmp_path, ("unplug_charger",), grid_size=8)
    route._unplug_training["unplug_charger"] = (
        np.asarray(
            [
                [0.20, -0.10, 1, 0, 0.50, 0.40],
                [0.22, -0.08, 0, 1, 0.52, 0.42],
                [0.24, -0.06, -1, 0, 0.54, 0.44],
                [0.26, -0.04, 0, -1, 0.56, 0.46],
            ],
            dtype=np.float32,
        ),
        np.tile(np.asarray([[-0.03, -0.02, -0.008]], np.float32), (4, 1)),
        np.arange(4, dtype=np.int64),
    )
    route._unplug_center_z["unplug_charger"] = np.full(4, 0.981, np.float32)
    image = np.full((16, 16, 3), 180, dtype=np.uint8)
    image[5:8, 7:12] = 10
    points = np.full((16, 16, 3), np.nan, dtype=np.float32)
    points[5:8, 7:12] = np.asarray([1.0, -0.10, 0.981], dtype=np.float32)
    selected = route.select("unplug_charger", image, image, wrist_points=points)
    assert not route.unplug_alignment_active
    assert route.unplug_alignment_rejection == "center_xy"
    np.testing.assert_array_equal(selected.translation_offset, np.zeros(3))


def test_terminal_nontermination_switches_to_next_observation_route(tmp_path):
    task_root = tmp_path / "close_box" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("close_box",),
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=2,
    )
    route.select("close_box", query, np.flip(query, axis=1))
    assert route.selected.path.name == "episode0.npz"
    route.cursor = len(route.selected.ee_pose) - 1
    pose = route.selected.ee_pose[-1]
    route.target(pose, 0.0)
    target, index = route.target(pose, 0.0)
    assert route.selected.path.name == "episode1.npz"
    assert route.alternate_reset_active
    assert index == 0
    np.testing.assert_allclose(target[:7], route.selected.ee_pose[0])


def test_slide_alternate_route_refreshes_train_handle_reference(tmp_path):
    task = "slide_cabinet_open"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    references = np.asarray(
        [[0.1, 0.2, 0.8], [0.3, 0.4, 0.9]], dtype=np.float32
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=2,
        slide_handle_alignment=True,
    )
    route._slide_handle_references[task] = references
    route._slide_handle_local_offsets[task] = np.zeros(3, dtype=np.float32)
    route.select(task, query, np.flip(query, axis=1))
    route.slide_alignment_applied = True
    route.cursor = len(route.selected.ee_pose) - 1
    pose = route.selected.ee_pose[-1]
    route.target(pose, 0.0)
    route.target(pose, 0.0)
    assert route.selected.path.name == "episode1.npz"
    np.testing.assert_array_equal(route.slide_reference_center, references[1])
    assert not route.slide_alignment_applied


def test_terminal_alternate_route_is_task_isolated_with_local_candidate_count(tmp_path):
    tasks = ("close_box", "close_microwave")
    for task in tasks:
        task_root = tmp_path / task / "variation0"
        task_root.mkdir(parents=True)
        _episode(task_root / "episode0.npz", (255, 20, 20))
        _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    route = RLBenchTrajectoryRoute(
        tmp_path,
        tasks,
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=1,
        alternate_route_tasks=("close_microwave",),
        alternate_route_max_candidates=2,
    )

    route.select("close_box", query, np.flip(query, axis=1))
    assert len(route.alternate_paths) == 1
    route.cursor = len(route.selected.ee_pose) - 1
    pose = route.selected.ee_pose[-1]
    route.target(pose, 0.0)
    route.target(pose, 0.0)
    assert route.selected.path.name == "episode0.npz"

    route.select("close_microwave", query, np.flip(query, axis=1))
    assert len(route.alternate_paths) == 2
    route.cursor = len(route.selected.ee_pose) - 1
    pose = route.selected.ee_pose[-1]
    route.target(pose, 0.0)
    route.target(pose, 0.0)
    assert route.selected.path.name == "episode1.npz"


def test_pick_alternate_route_preserves_observed_object_and_target_alignment(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for index, color in enumerate(
        ((255, 20, 20), (220, 30, 30), (200, 20, 20), (180, 20, 20), (160, 20, 20))
    ):
        _episode(task_root / f"episode{index}.npz", color)
    _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    object_center = np.asarray([0.08, 0.02, 0.04], dtype=np.float32)
    target_center = np.asarray([0.10, 0.03, 0.05], dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: object_center.copy(),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: target_center.copy(),
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=2,
        alternate_route_tasks=(task,),
        alternate_route_max_candidates=2,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: np.asarray(
            [[0.08, 0.02, 0.04], [0.12, 0.02, 0.04]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_red_target_centers",
        lambda _task: np.asarray(
            [[0.10, 0.03, 0.05], [0.14, 0.03, 0.05]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: np.asarray([0.0, 0.0, 0.01], dtype=np.float32),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.asarray([0.0, 0.0, 0.01], dtype=np.float32),
    )

    route.select(task, query, np.flip(query, axis=1), points, None)

    assert len(route.alternate_paths) == 2
    assert route.pick_initial_center == pytest.approx(object_center)
    assert route.pick_initial_target_center == pytest.approx(target_center)
    assert route._activate_next_generic_route()
    expected_grasp = object_center + route._task_grasp_offset(task)
    np.testing.assert_allclose(
        route.selected.translation_offset,
        expected_grasp - route.selected.ee_pose[route.selected.alignment_index, :3],
    )
    np.testing.assert_allclose(
        route.selected.final_translation_offset,
        route.selected.translation_offset,
    )


def test_pick_single_spatial_candidate_gets_one_route_native_regrasp(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    object_center = np.asarray([0.03, 0.0, 0.01], dtype=np.float32)
    target_center = np.asarray([0.05, 0.0, 0.01], dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: object_center.copy(),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: target_center.copy(),
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=2,
        alternate_route_tasks=(task,),
        alternate_route_max_candidates=2,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: object_center[None],
    )
    monkeypatch.setattr(
        route,
        "_task_red_target_centers",
        lambda _task: target_center[None],
    )
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, query, np.flip(query, axis=1), points, None)

    assert route.alternate_paths == [selected.path, selected.path]
    assert route._activate_next_generic_route()
    assert route.selected.path == selected.path
    assert not route._activate_next_generic_route()


def test_pick_retry_is_default_off_and_does_not_change_initial_route(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: np.asarray([0.03, 0.0, 0.01], dtype=np.float32),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: None,
    )
    route = RLBenchTrajectoryRoute(tmp_path, (task,), grid_size=8)
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, query, np.flip(query, axis=1), points, None)

    assert selected.path.name == "episode0.npz"
    assert route.alternate_paths == []


def test_pick_route_grasp_alignment_and_height_use_selected_train_geometry(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    query_center = np.asarray([0.018, -0.006, 0.032], dtype=np.float32)
    route_center = np.asarray([0.01, 0.0, 0.032], dtype=np.float32)
    route_offset = np.asarray([0.012, 0.006, -0.032], dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: query_center.copy(),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: None,
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        pick_route_grasp_alignment=True,
        pick_grasp_height_offset_m=0.015,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: route_center[None],
    )
    monkeypatch.setattr(
        route,
        "_task_route_grasp_offset",
        lambda _task, _index: route_offset.copy(),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, query, np.flip(query, axis=1), points, None)

    adjusted_offset = route_offset.copy()
    adjusted_offset[2] += 0.015
    desired_grasp = query_center + adjusted_offset
    np.testing.assert_allclose(
        selected.ee_pose[selected.alignment_index, :3]
        + selected.translation_offset,
        desired_grasp,
        atol=1e-6,
    )
    np.testing.assert_allclose(route.pick_active_grasp_offset, adjusted_offset)


def test_pick_wrist_grasp_alignment_uses_wrist_centroid_and_train_offset(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    front = np.zeros((12, 12, 3), dtype=np.uint8)
    front[2:8, 2:7] = (255, 20, 20)
    wrist = np.flip(front, axis=1).copy()
    points = np.zeros((12, 12, 3), dtype=np.float32)
    front_center = np.asarray([0.018, -0.006, 0.032], dtype=np.float32)
    wrist_center = np.asarray([0.038, 0.004, 0.027], dtype=np.float32)
    wrist_offset = np.asarray([-0.008, -0.004, -0.027], dtype=np.float32)

    def object_center(rgb, _points):
        return wrist_center.copy() if np.array_equal(rgb, wrist) else front_center.copy()

    monkeypatch.setattr(trajectory_route_module, "red_object_centroid", object_center)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: None,
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        pick_wrist_grasp_alignment=True,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: front_center[None],
    )
    monkeypatch.setattr(
        route,
        "_task_wrist_grasp_offset",
        lambda _task: wrist_offset.copy(),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, front, wrist, points, points)

    desired_grasp = wrist_center + wrist_offset
    np.testing.assert_allclose(
        selected.ee_pose[selected.alignment_index, :3]
        + selected.translation_offset,
        desired_grasp,
        atol=1e-6,
    )
    np.testing.assert_allclose(route.pick_initial_wrist_center, wrist_center)
    np.testing.assert_allclose(route.pick_active_grasp_offset, wrist_offset)


def test_pick_observed_regrasp_refreshes_center_and_resets_contact_gate(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for index, color in enumerate(
        (
            (255, 20, 20),
            (220, 30, 30),
            (200, 20, 20),
            (180, 20, 20),
            (160, 20, 20),
        )
    ):
        _episode(task_root / f"episode{index}.npz", color)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    initial_center = np.asarray([0.018, -0.006, 0.032], dtype=np.float32)
    live_center = np.asarray([0.180, 0.040, 0.032], dtype=np.float32)
    grasp_offset = np.asarray([0.012, 0.006, -0.032], dtype=np.float32)
    active_center = [initial_center]
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: active_center[0].copy(),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: None,
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        alternate_route_after=1,
        max_route_candidates=5,
        alternate_route_tasks=(task,),
        alternate_route_max_candidates=5,
        pick_observed_regrasp=True,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: np.repeat(initial_center[None], 5, axis=0),
    )
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: grasp_offset.copy(),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )
    route.select(task, image, image, points, None)
    assert len(route.alternate_paths) == 5
    assert route.alternate_paths[0].name == "episode0.npz"

    active_center[0] = live_center
    assert route._activate_next_generic_route(image, points)
    desired = live_center + grasp_offset
    np.testing.assert_allclose(
        route.selected.ee_pose[route.selected.alignment_index, :3]
        + route.selected.translation_offset,
        desired,
        atol=1e-6,
    )
    route.cursor = route.selected.alignment_index - 1
    far_pose = route.selected.ee_pose[route.selected.alignment_index].copy()
    far_pose[:3] -= 0.04
    gated_target, _ = route.target(far_pose, 1.0, lookahead=1)
    assert gated_target[7] == 1.0
    route.grasp_dwell_count = 4
    route.grasp_dwell_complete = True
    assert route._activate_next_generic_route(image, points)
    assert route.grasp_dwell_count == 0
    assert not route.grasp_dwell_complete
    assert not route.pick_regrasp_center_refreshed
    np.testing.assert_allclose(
        route.selected.ee_pose[route.selected.alignment_index, :3]
        + route.selected.translation_offset,
        desired,
        atol=1e-6,
    )
    route.cursor = 0
    route.target(
        route.selected.ee_pose[0],
        1.0,
        lookahead=1,
        front_rgb=image,
        front_points=points,
    )
    assert route.pick_regrasp_center_refreshed


def test_pick_object_only_route_does_not_trade_grasp_for_target_proximity(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[2:8, 3:9] = (255, 20, 20)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    query_object = np.asarray([0.02, 0.0, 0.03], dtype=np.float32)
    query_target = np.asarray([0.20, 0.0, 0.03], dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_centroid",
        lambda *_args: query_object.copy(),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: query_target.copy(),
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        pick_object_only_route=True,
        pick_final_alignment_max_shift_m=0.40,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: np.asarray(
            [[0.02, 0.0, 0.03], [0.12, 0.0, 0.03]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_red_target_centers",
        lambda _task: np.asarray(
            [[0.40, 0.0, 0.03], [0.20, 0.0, 0.03]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )
    monkeypatch.setattr(
        route,
        "_task_final_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, image, image, points, None)

    assert selected.path.name == "episode0.npz"
    np.testing.assert_allclose(
        selected.ee_pose[-1, :3] + selected.final_translation_offset,
        query_target,
        atol=1e-6,
    )


def test_red_object_geometry_recovers_undirected_tabletop_axis():
    rgb = np.zeros((9, 9, 3), dtype=np.uint8)
    points = np.zeros((9, 9, 3), dtype=np.float32)
    for column in range(2, 7):
        rgb[4, column] = (255, 10, 10)
        points[4, column] = (0.01 * column, 0.02, 0.78)
    geometry = red_object_geometry(rgb, points)
    assert geometry is not None
    centre, axis = geometry
    np.testing.assert_allclose(centre, [0.04, 0.02, 0.78], atol=1e-6)
    assert abs(float(axis @ np.asarray([1.0, 0.0], np.float32))) > 0.99


def test_pick_axis_route_prefers_orientation_matched_train_route(
    tmp_path, monkeypatch
):
    task = "pick_and_lift"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (255, 20, 20))
    _episode(task_root / "episode1.npz", (20, 255, 20))
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    points = np.zeros((12, 12, 3), dtype=np.float32)
    query_center = np.asarray([0.0, 0.0, 0.78], dtype=np.float32)
    monkeypatch.setattr(
        trajectory_route_module,
        "red_object_geometry",
        lambda *_args: (
            query_center.copy(),
            np.asarray([1.0, 0.0], dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        trajectory_route_module,
        "red_target_centroid",
        lambda *_args: None,
    )
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        pick_object_only_route=True,
        pick_object_axis_weight_m_per_rad=0.10,
    )
    monkeypatch.setattr(
        route,
        "_task_red_centers",
        lambda _task: np.asarray(
            [[0.0, 0.0, 0.78], [0.02, 0.0, 0.78]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_red_axes",
        lambda _task: np.asarray(
            [[0.0, 1.0], [1.0, 0.0]], dtype=np.float32
        ),
    )
    monkeypatch.setattr(
        route,
        "_task_red_target_centers",
        lambda _task: np.full((2, 3), np.nan, dtype=np.float32),
    )
    monkeypatch.setattr(
        route,
        "_task_grasp_offset",
        lambda _task: np.zeros(3, dtype=np.float32),
    )

    selected = route.select(task, image, image, points, None)

    assert selected.path.name == "episode1.npz"


def test_terminal_extension_continues_demonstrated_motion_direction(tmp_path):
    task_root = tmp_path / "open_fridge" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (20, 40, 80))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), grid_size=8, terminal_extension_m=0.05
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    selected = route.select("open_fridge", image, image)
    np.testing.assert_allclose(
        selected.final_translation_offset,
        np.asarray([0.05, 0.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )


def test_open_fridge_alignment_retrieval_gate_preserves_confident_route(tmp_path):
    task_root = tmp_path / "open_fridge" / "variation0"
    task_root.mkdir(parents=True)
    path = task_root / "episode0.npz"
    _episode(path, (20, 40, 80))
    with np.load(path) as episode:
        matched_front = episode["front_rgb"][0]
        matched_wrist = episode["wrist_rgb"][0]

    confident = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        grid_size=8,
        open_fridge_alignment=True,
        open_fridge_alignment_min_retrieval_distance=0.01,
    )
    selected = confident.select("open_fridge", matched_front, matched_wrist)
    assert selected.retrieval_distance < 0.01
    assert not confident.open_fridge_alignment_query_active
    assert confident.open_fridge_alignment_bypassed

    uncertain = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        grid_size=8,
        open_fridge_alignment=True,
        open_fridge_alignment_min_retrieval_distance=0.01,
    )
    shifted = np.full_like(matched_front, 255)
    selected = uncertain.select("open_fridge", shifted, shifted)
    assert selected.retrieval_distance >= 0.01
    assert uncertain.open_fridge_alignment_query_active
    assert not uncertain.open_fridge_alignment_bypassed


def test_open_fridge_surface_measurement_recovers_observed_plane_normal():
    normal = np.asarray([0.5, 0.8660254], dtype=np.float32)
    surface = np.asarray([0.5194, 0.0107], dtype=np.float32)
    rgb, points = _fridge_surface(normal, surface)
    result = open_fridge_handle_surface_measurement(
        rgb,
        points,
        np.asarray([0.5, 0.0, 1.296], dtype=np.float32),
        np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert result is not None
    measured, observed_normal, count, cosine, ratio = result
    np.testing.assert_allclose(measured, surface, atol=1e-3)
    np.testing.assert_allclose(observed_normal, normal, atol=1e-5)
    assert count == 32 * 32
    assert 0.49 <= cosine <= 0.51
    assert 0.05 <= ratio <= 0.08


def test_open_fridge_local_alignment_rotates_grasp_and_pull_frame(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_alignment=True
    )
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 2] = 1.296
    pose[:21, 0] = np.linspace(0.30, 0.50, 21)
    pose[21:, 0] = np.linspace(0.495, 0.40, 19)
    pose[21:, 1] = np.linspace(-0.005, -0.10, 19)
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route.cursor = 15
    route._open_fridge_statistics["open_fridge"] = OpenFridgeContactStatistics(
        normal_offset=0.02208,
        tangent_offset=0.00050,
        normal_offset_std=0.00061,
        tangent_offset_std=0.00037,
        circle_radius=0.31676,
        circle_residual=0.00028,
        episodes=74,
    )
    normal = np.asarray([0.5, 0.8660254], dtype=np.float32)
    surface = np.asarray([0.5194, 0.0107], dtype=np.float32)
    rgb, points = _fridge_surface(normal, surface)
    assert route.maybe_align_open_fridge_grasp(rgb, points, pose[15], 1.0)
    desired = (
        surface
        + 0.02208 * normal
        + 0.00050 * np.asarray([-normal[1], normal[0]], dtype=np.float32)
    )
    contact = pose[20, :3] + route._offset_for_index(20)
    np.testing.assert_allclose(contact[:2], desired, atol=1e-3)
    yaw = np.pi / 3.0
    rotation = np.asarray(
        [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
        dtype=np.float32,
    )
    expected_later = contact[:2] + rotation @ (pose[30, :2] - pose[20, :2])
    later = pose[30, :3] + route._offset_for_index(30)
    np.testing.assert_allclose(later[:2], expected_later, atol=1e-5)
    assert route.open_fridge_alignment_active

    # Door geometry rotates the XY hinge path, but train-only contact
    # quaternions show that rotating the gripper itself is incorrect.
    np.testing.assert_allclose(route._orientation_for_index(30), pose[30, 3:7])


def test_open_fridge_local_alignment_composes_global_translation(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_max_shift_m=0.15,
    )
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 2] = 1.296
    pose[:21, 0] = np.linspace(0.30, 0.50, 21)
    pose[21:, 0] = np.linspace(0.495, 0.40, 19)
    pose[21:, 1] = np.linspace(-0.005, -0.10, 19)
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    global_offset = np.asarray([0.02, 0.08, 0.0], dtype=np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.1,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=global_offset.copy(),
        final_translation_offset=global_offset.copy(),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route.cursor = 15
    route._open_fridge_statistics["open_fridge"] = OpenFridgeContactStatistics(
        normal_offset=0.02208,
        tangent_offset=0.00050,
        normal_offset_std=0.00061,
        tangent_offset_std=0.00037,
        circle_radius=0.31676,
        circle_residual=0.00028,
        episodes=74,
    )
    normal = np.asarray([0.5, 0.8660254], dtype=np.float32)
    surface = np.asarray([0.5394, 0.0907], dtype=np.float32)
    rgb, points = _fridge_surface(normal, surface)
    current = pose[15].copy()
    current[:3] += route._offset_for_index(15)

    assert route.maybe_align_open_fridge_grasp(
        rgb, points, current, 1.0
    ), route.open_fridge_alignment_rejection
    desired = (
        surface
        + 0.02208 * normal
        + 0.00050 * np.asarray([-normal[1], normal[0]], dtype=np.float32)
    )
    contact = pose[20, :3] + route._offset_for_index(20)
    np.testing.assert_allclose(contact[:2], desired, atol=1e-3)


def test_open_fridge_small_yaw_orientation_compensation_is_opt_in_and_capped(
    tmp_path,
):
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 3:7] = np.asarray([-0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
        scene_yaw_delta=0.074,
    )

    default_route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_alignment=True
    )
    default_route.selected_task = "open_fridge"
    default_route.selected = selected
    np.testing.assert_allclose(
        default_route._orientation_for_index(20), pose[20, 3:7]
    )

    compensated_route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_orientation_yaw_cap_rad=0.10,
    )
    compensated_route.selected_task = "open_fridge"
    compensated_route.selected = selected
    expected = quaternion_multiply_xyzw(
        quaternion_from_rpy_xyzw(np.asarray([0.0, 0.0, 0.074], np.float32)),
        pose[20, 3:7],
    )
    np.testing.assert_allclose(
        compensated_route._orientation_for_index(20), expected, atol=1e-6
    )

    compensated_route.selected = replace(selected, scene_yaw_delta=0.101)
    np.testing.assert_allclose(
        compensated_route._orientation_for_index(20), pose[20, 3:7]
    )


def test_open_fridge_orientation_yaw_cap_rejects_unsafe_configuration(tmp_path):
    with pytest.raises(ValueError, match="orientation yaw cap"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("open_fridge",),
            open_fridge_orientation_yaw_cap_rad=0.251,
        )


def test_open_fridge_waits_at_reached_pregrasp_before_measurement(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_alignment=True
    )
    pose = np.zeros((30, 7), dtype=np.float32)
    pose[:, 0] = np.linspace(0.30, 0.59, 30)
    pose[:, 2] = 1.296
    pose[:, 6] = 1.0
    gripper = np.ones(30, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route.cursor = 16
    for _ in range(30):
        target, index = route.target(pose[5], 1.0, lookahead=2)
    assert index == 15
    assert target[7] == 1.0
    np.testing.assert_allclose(target[:7], pose[15])
    assert not route.open_fridge_alignment_bypassed
    assert route.open_fridge_pregrasp_wait_count == 30


def test_open_fridge_contact_dwell_is_finite(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_alignment=True
    )
    pose = np.zeros((35, 7), dtype=np.float32)
    pose[:, 0] = np.linspace(0.30, 0.64, 35)
    pose[:, 2] = 1.296
    pose[:, 6] = 1.0
    gripper = np.ones(35, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route.open_fridge_alignment_active = True
    route.cursor = 20
    blocked_pose = pose[20].copy()
    blocked_pose[1] += 0.05
    indices = [route.target(blocked_pose, 0.0, lookahead=2)[1] for _ in range(12)]
    assert indices == [20] * 12
    assert route.grasp_dwell_complete
    _, next_index = route.target(blocked_pose, 0.0, lookahead=2)
    assert next_index > 20


def test_open_fridge_alignment_ood_plane_falls_back(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_alignment=True
    )
    pose = np.zeros((30, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 2] = 1.296
    pose[:21, 0] = np.linspace(0.30, 0.50, 21)
    gripper = np.ones(30, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route.cursor = 15
    rgb = np.full((32, 32, 3), 60, dtype=np.uint8)
    xx, yy = np.meshgrid(
        np.linspace(0.45, 0.55, 32), np.linspace(-0.05, 0.05, 32)
    )
    points = np.stack([xx, yy, np.full_like(xx, 1.296)], axis=-1).astype(np.float32)
    assert not route.maybe_align_open_fridge_grasp(
        rgb, points, pose[15], 1.0
    )
    assert route.open_fridge_alignment_rejection in {
        "normal_direction",
        "plane_geometry",
    }
    np.testing.assert_allclose(route.selected.translation_offset, 0.0)
    for _ in range(3):
        route.maybe_align_open_fridge_grasp(rgb, points, pose[15], 1.0)
    assert route.open_fridge_alignment_bypassed
    assert route.open_fridge_alignment_attempts == 4


def test_open_fridge_circle_extension_follows_fitted_hinge():
    radius = 0.317
    angles = np.linspace(1.8, 0.55, 80, dtype=np.float32)
    pose = np.zeros((80, 7), dtype=np.float32)
    pose[:, 0] = 0.60 + radius * np.cos(angles)
    pose[:, 1] = -0.18 + radius * np.sin(angles)
    pose[:, 2] = 1.296
    pose[:, 6] = 1.0
    result = open_fridge_circle_extension(pose, 0, 0.03)
    assert result is not None
    delta, yaw, fitted_radius, residual = result
    assert yaw < 0.0
    np.testing.assert_allclose(fitted_radius, radius, atol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(delta[:2]),
        2.0 * radius * np.sin(0.03 / radius / 2.0),
        atol=1e-5,
    )
    assert residual < 1e-5


def test_open_fridge_front_coarse_alignment_reaches_shifted_wrist_pregrasp(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_front_coarse_alignment=True,
    )
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 2] = 1.296
    pose[:21, 0] = np.linspace(0.30, 0.50, 21)
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    route._open_fridge_statistics["open_fridge"] = OpenFridgeContactStatistics(
        normal_offset=0.02208,
        tangent_offset=0.00050,
        normal_offset_std=0.00061,
        tangent_offset_std=0.00037,
        circle_radius=0.31676,
        circle_residual=0.00028,
        episodes=74,
    )
    normal = np.asarray([0.5, 0.8660254], dtype=np.float32)
    surface = np.asarray([0.5194, 0.0107], dtype=np.float32)
    rgb, points = _fridge_surface(normal, surface)
    route.cursor = 19
    assert route.maybe_coarse_align_open_fridge_grasp(rgb, points, 1.0)
    assert route.open_fridge_coarse_alignment_active
    assert not route.open_fridge_alignment_active
    assert route.cursor == 0
    shift = route.selected.translation_offset.copy()
    assert 0.0 < np.linalg.norm(shift[:2]) < route.open_fridge_max_shift_m

    route.cursor = 15
    reached = pose[15].copy()
    reached[:3] += route._offset_for_index(15)
    assert route.maybe_align_open_fridge_grasp(rgb, points, reached, 1.0)
    assert route.open_fridge_alignment_active


def test_open_fridge_front_coarse_alignment_fails_closed_on_ood_plane(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_front_coarse_alignment=True,
    )
    pose = np.zeros((30, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    pose[:, 2] = 1.296
    pose[:21, 0] = np.linspace(0.30, 0.50, 21)
    gripper = np.ones(30, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    rgb = np.full((32, 32, 3), 60, dtype=np.uint8)
    xx, yy = np.meshgrid(
        np.linspace(0.45, 0.55, 32), np.linspace(-0.05, 0.05, 32)
    )
    points = np.stack([xx, yy, np.full_like(xx, 1.296)], axis=-1).astype(np.float32)
    assert not route.maybe_coarse_align_open_fridge_grasp(rgb, points, 1.0)
    assert route.open_fridge_coarse_rejection in {
        "front_normal_direction",
        "front_plane_geometry",
    }
    np.testing.assert_array_equal(route.selected.translation_offset, np.zeros(3))


def test_open_fridge_front_coarse_rejection_is_observable_and_deduplicated(
    tmp_path, capsys
):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_front_coarse_alignment=True,
    )
    pose = np.zeros((30, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    gripper = np.ones(30, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_fridge"
    assert not route.maybe_coarse_align_open_fridge_grasp(
        np.zeros((8, 8, 3), dtype=np.uint8), None, 1.0
    )
    assert not route.maybe_coarse_align_open_fridge_grasp(
        np.zeros((8, 8, 3), dtype=np.uint8), None, 1.0
    )
    output = capsys.readouterr().out
    assert output.count("reason=missing_front_points") == 1
    assert route.open_fridge_coarse_rejection == "missing_front_points"


def test_open_fridge_train_boundary_excludes_episode80(tmp_path):
    task_root = tmp_path / "open_fridge" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (20, 40, 80))
    _episode(task_root / "episode80.npz", (255, 20, 20))
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        max_train_episode_index=89,
        grid_size=8,
        open_fridge_alignment=True,
    )
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    selected = route.select("open_fridge", query, np.flip(query, axis=1))
    assert selected.path.name == "episode0.npz"


def test_open_box_lid_measurement_matches_train_envelope():
    centre = np.asarray([0.25, -0.05], dtype=np.float32)
    yaw = 0.12
    rgb, points = _box_lid_surface(centre, yaw)
    reference = np.asarray([0.20, 0.08, 0.904], dtype=np.float32)
    result = open_box_lid_measurement(rgb, points, reference)
    assert result is not None
    measured, axis, count, ratio, height = result
    np.testing.assert_allclose(measured, centre, atol=1e-5)
    np.testing.assert_allclose(
        axis, np.asarray([np.cos(yaw), np.sin(yaw)]), atol=1e-5
    )
    assert count == 23 * 16
    assert 0.45 <= ratio <= 0.65
    assert height == pytest.approx(0.014, abs=1e-5)


def test_open_box_alignment_is_route_relative_and_contact_bounded(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_box",), open_box_alignment=True
    )
    pose = np.zeros((50, 7), dtype=np.float32)
    pose[:, 2] = 0.904
    pose[:, 6] = 1.0
    pose[:, 0] = np.linspace(0.30, 0.05, 50)
    pose[:, 1] = np.linspace(0.20, -0.20, 50)
    gripper = np.ones(50, dtype=np.float32)
    gripper[30:] = 0.0
    route_centre = np.asarray([0.25, -0.05], dtype=np.float32)
    route_axis = np.asarray([1.0, 0.0], dtype=np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=30,
    )
    route.selected_task = "open_box"
    route.open_box_route_measurement = (
        route_centre,
        route_axis,
        250,
        0.55,
        0.014,
    )
    yaw = 0.10
    live_centre = np.asarray([0.275, -0.065], dtype=np.float32)
    rgb, points = _box_lid_surface(live_centre, yaw)
    assert route.maybe_align_open_box_grasp(rgb, points, 1.0)
    rotation = np.asarray(
        [
            [np.cos(yaw), -np.sin(yaw)],
            [np.sin(yaw), np.cos(yaw)],
        ],
        dtype=np.float32,
    )
    expected_contact = live_centre + rotation @ (pose[30, :2] - route_centre)
    aligned_contact = pose[30, :3] + route._offset_for_index(30)
    np.testing.assert_allclose(aligned_contact[:2], expected_contact, atol=1e-5)
    np.testing.assert_allclose(
        route._orientation_for_index(30),
        quaternion_from_rpy_xyzw(np.asarray([0.0, 0.0, yaw], np.float32)),
        atol=1e-5,
    )

    route.cursor = route.selected.alignment_index
    aligned_pose = pose[30].copy()
    aligned_pose[:3] += route._offset_for_index(30)
    aligned_pose[3:7] = route._orientation_for_index(30)
    indices = [route.target(aligned_pose, 0.0, lookahead=1)[1] for _ in range(4)]
    assert indices == [route.selected.alignment_index] * 4
    assert route.grasp_dwell_complete


def test_open_box_alignment_is_default_off_and_train_bounded(tmp_path):
    task_root = tmp_path / "open_box" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (20, 40, 80), pose_z=0.904)
    _episode(task_root / "episode80.npz", (255, 20, 20), pose_z=0.904)
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_box",), max_train_episode_index=89, grid_size=8
    )
    selected = route.select("open_box", query, np.flip(query, axis=1))
    assert selected.path.name == "episode0.npz"
    assert not route.maybe_align_open_box_grasp(
        query, np.zeros_like(query, dtype=np.float32), 1.0
    )


def test_open_microwave_surface_measurement_matches_train_envelope():
    normal = np.asarray([0.10, 0.9949874], dtype=np.float32)
    surface = np.asarray([0.38, 0.08], dtype=np.float32)
    rgb, points = _microwave_surface(normal, surface)
    result = open_microwave_handle_surface_measurement(
        rgb,
        points,
        np.asarray([0.38, 0.10, 0.889], dtype=np.float32),
        normal,
    )
    assert result is not None
    measured, observed_normal, count, cosine, ratio = result
    np.testing.assert_allclose(measured, surface, atol=3e-3)
    assert abs(float(observed_normal @ normal)) > 0.97
    assert count == 48 * 48
    assert cosine > 0.99
    assert 0.005 <= ratio <= 0.05


def test_open_microwave_alignment_uses_selected_route_relative_geometry(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_microwave",), open_microwave_alignment=True
    )
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 0] = 0.36
    pose[:, 2] = 0.889
    pose[:, 6] = 1.0
    pose[:21, 1] = np.linspace(-0.09, 0.11, 21)
    pose[21:, 0] = np.linspace(0.36, -0.05, 19)
    pose[21:, 1] = np.linspace(0.10, -0.20, 19)
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
    )
    route.selected_task = "open_microwave"
    route.cursor = 15
    route_surface = np.asarray([0.36, 0.09], dtype=np.float32)
    route_normal = np.asarray([0.0, 1.0], dtype=np.float32)
    route.open_microwave_route_measurement = (
        route_surface,
        route_normal,
        2304,
        1.0,
        0.015,
    )
    yaw = 0.10
    live_normal = np.asarray([np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    live_surface = np.asarray([0.38, 0.08], dtype=np.float32)
    rgb, points = _microwave_surface(live_normal, live_surface)
    live_measurement = open_microwave_handle_surface_measurement(
        rgb, points, pose[20, :3], live_normal
    )
    assert live_measurement is not None
    assert route.maybe_align_open_microwave_grasp(rgb, points, pose[15], 1.0)
    measured_surface = live_measurement[0]
    measured_normal = live_measurement[1]
    measured_yaw = float(
        np.arctan2(
            route_normal[0] * measured_normal[1]
            - route_normal[1] * measured_normal[0],
            route_normal @ measured_normal,
        )
    )
    rotation = np.asarray(
        [
            [np.cos(measured_yaw), -np.sin(measured_yaw)],
            [np.sin(measured_yaw), np.cos(measured_yaw)],
        ],
        dtype=np.float32,
    )
    expected_contact = measured_surface + rotation @ (
        pose[20, :2] - route_surface
    )
    aligned_contact = pose[20, :3] + route._offset_for_index(20)
    np.testing.assert_allclose(aligned_contact[:2], expected_contact, atol=1e-5)
    expected_later = expected_contact + rotation @ (pose[30, :2] - pose[20, :2])
    aligned_later = pose[30, :3] + route._offset_for_index(30)
    np.testing.assert_allclose(aligned_later[:2], expected_later, atol=1e-5)
    np.testing.assert_allclose(
        route._orientation_for_index(30),
        quaternion_from_rpy_xyzw(
            np.asarray([0.0, 0.0, measured_yaw], np.float32)
        ),
        atol=1e-5,
    )


def test_open_microwave_alignment_is_opt_in_and_train_bounded(tmp_path):
    task_root = tmp_path / "open_microwave" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (20, 40, 80), pose_z=0.889)
    _episode(task_root / "episode80.npz", (255, 20, 20), pose_z=0.889)
    query = np.zeros((12, 12, 3), dtype=np.uint8)
    query[2:8, 3:9] = (255, 20, 20)
    disabled = RLBenchTrajectoryRoute(
        tmp_path, ("open_microwave",), max_train_episode_index=89, grid_size=8
    )
    selected = disabled.select("open_microwave", query, np.flip(query, axis=1))
    assert selected.path.name == "episode0.npz"
    assert not disabled.maybe_align_open_microwave_grasp(
        query, np.zeros_like(query, dtype=np.float32), selected.ee_pose[0], 1.0
    )


def _diagnostic_microwave_route(tmp_path, enabled=False):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_microwave",), open_microwave_outcome_diagnostics=enabled
    )
    pose = np.zeros((40, 7), dtype=np.float32)
    pose[:, 0] = 0.38
    pose[:, 1] = np.linspace(-0.10, 0.20, len(pose), dtype=np.float32)
    pose[:, 2] = 0.889
    pose[:, 6] = 1.0
    gripper = np.ones(40, dtype=np.float32)
    gripper[20:] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0,
        ee_pose=pose, gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32), alignment_index=20,
    )
    route.selected_task = "open_microwave"
    route.cursor = 20
    return route


def test_open_microwave_outcome_diagnostic_logs_policy_visible_metrics(tmp_path, capsys):
    route = _diagnostic_microwave_route(tmp_path, enabled=True)
    rgb, points = _microwave_surface(
        np.asarray([0.0, 1.0], np.float32), np.asarray([0.38, 0.08], np.float32)
    )
    pose = route.selected.ee_pose[20].copy()
    route.observe_open_microwave_outcome(rgb, points, pose, 1.0)
    route.observe_open_microwave_outcome(rgb, points, pose, 0.0)
    output = capsys.readouterr().out
    for field in (
        "cursor", "gripper", "retry_count", "retry_phase", "ee", "handle",
        "handle_displacement", "handle_ee_distance", "measurement_count",
        "measurement_cosine", "measurement_ratio",
    ):
        assert field in output


def test_open_microwave_outcome_diagnostic_is_action_neutral(tmp_path):
    (tmp_path / "disabled").mkdir()
    (tmp_path / "enabled").mkdir()
    disabled = _diagnostic_microwave_route(tmp_path / "disabled")
    enabled = _diagnostic_microwave_route(tmp_path / "enabled", enabled=True)
    rgb, points = _microwave_surface(
        np.asarray([0.0, 1.0], np.float32), np.asarray([0.38, 0.08], np.float32)
    )
    pose = enabled.selected.ee_pose[20].copy()
    enabled.observe_open_microwave_outcome(rgb, points, pose, 0.0)
    enabled_action, enabled_index = enabled.target(pose, 0.0, lookahead=4)
    disabled_action, disabled_index = disabled.target(pose, 0.0, lookahead=4)
    np.testing.assert_array_equal(enabled_action, disabled_action)
    assert enabled_index == disabled_index


def test_open_microwave_outcome_diagnostic_is_default_off(tmp_path, capsys):
    route = _diagnostic_microwave_route(tmp_path)
    rgb, points = _microwave_surface(
        np.asarray([0.0, 1.0], np.float32), np.asarray([0.38, 0.08], np.float32)
    )
    route.observe_open_microwave_outcome(rgb, points, route.selected.ee_pose[20], 1.0)
    assert capsys.readouterr().out == ""


def test_open_microwave_original_route_retry_is_disabled_by_default(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_microwave",), open_microwave_alignment=True
    )
    pose = np.zeros((50, 7), dtype=np.float32)
    pose[:, 0] = np.linspace(0.30, -0.10, 50)
    pose[:, 1] = np.linspace(0.05, -0.25, 50)
    pose[:, 2] = 0.889
    pose[:, 6] = 1.0
    gripper = np.ones(50, dtype=np.float32)
    gripper[30:] = 0.0
    aligned = np.asarray([0.04, -0.02, 0.0], dtype=np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=aligned.copy(),
        final_translation_offset=aligned.copy(),
        alignment_index=30,
        scene_yaw_delta=0.08,
    )
    route.selected_task = "open_microwave"
    route.open_microwave_alignment_active = True
    route.open_microwave_original_transform = (
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        0.0,
    )
    route.cursor = len(pose) - 1
    route.terminal_dwell_count = 7
    current = pose[-1].copy()
    current[:3] += route._offset_for_index(len(pose) - 1)
    route.target(current, 0.0)
    assert route.open_microwave_retry_count == 0
    assert route.open_microwave_retry_phase is None
    np.testing.assert_array_equal(route.selected.translation_offset, aligned)


def test_open_microwave_retry_restores_and_replays_original_route_once(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_microwave",),
        open_microwave_alignment=True,
        open_microwave_original_route_retry=True,
    )
    pose = np.zeros((50, 7), dtype=np.float32)
    pose[:, 0] = np.linspace(0.30, -0.10, 50)
    pose[:, 1] = np.linspace(0.05, -0.25, 50)
    pose[:, 2] = 0.889
    pose[:, 6] = 1.0
    gripper = np.ones(50, dtype=np.float32)
    gripper[30:] = 0.0
    aligned = np.asarray([0.04, -0.02, 0.0], dtype=np.float32)
    original = np.asarray([0.002, 0.001, 0.0], dtype=np.float32)
    original_final = np.asarray([0.003, 0.002, 0.0], dtype=np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=aligned.copy(),
        final_translation_offset=aligned.copy(),
        alignment_index=30,
        scene_yaw_delta=0.08,
    )
    route.selected_task = "open_microwave"
    route.open_microwave_alignment_active = True
    route.open_microwave_original_transform = (
        original.copy(),
        original_final.copy(),
        0.01,
    )
    route.cursor = len(pose) - 1
    route.terminal_dwell_count = 7
    current = pose[-1].copy()
    current[:3] += route._offset_for_index(len(pose) - 1)

    release_target, _ = route.target(current, 0.0)
    assert release_target[7] == 1.0
    assert route.open_microwave_retry_count == 1
    assert route.open_microwave_retry_phase == "open"
    assert route.open_microwave_alignment_bypassed
    assert not route.open_microwave_alignment_active
    np.testing.assert_array_equal(route.selected.translation_offset, original)
    np.testing.assert_array_equal(
        route.selected.final_translation_offset, original_final
    )
    assert route.selected.scene_yaw_delta == pytest.approx(0.01)

    route.target(release_target[:7], 1.0)
    assert route.open_microwave_retry_phase == "approach"
    pregrasp_index = route.selected.alignment_index - 24
    pregrasp = pose[pregrasp_index].copy()
    pregrasp[:3] += route._offset_for_index(pregrasp_index)
    replay_target, replay_index = route.target(pregrasp, 1.0)
    assert replay_index == pregrasp_index
    assert replay_target[7] == 1.0
    assert route.open_microwave_retry_phase is None
    assert route.cursor == pregrasp_index
    assert route.open_microwave_retry_count == 1


def test_open_microwave_rank2_fallback_is_bounded_and_realignable(tmp_path):
    task_root = tmp_path / "open_microwave" / "variation0"
    task_root.mkdir(parents=True)
    fallback_pose = np.zeros((30, 7), dtype=np.float32)
    fallback_pose[:, 0] = np.linspace(0.20, -0.10, 30)
    fallback_pose[:, 1] = np.linspace(0.05, -0.25, 30)
    fallback_pose[:, 2] = 0.889
    fallback_pose[:, 6] = 1.0
    fallback_gripper = np.ones(30, dtype=np.float32)
    fallback_gripper[18:] = 0.0
    fallback_path = task_root / "episode16.npz"
    np.savez(fallback_path, ee_pose=fallback_pose, gripper=fallback_gripper)

    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_microwave",),
        open_microwave_alignment=True,
        open_microwave_original_route_retry=True,
        open_microwave_rank2_fallback=True,
    )
    primary_pose = fallback_pose.copy()
    route.selected = SelectedTrajectory(
        path=task_root / "episode1.npz",
        retrieval_distance=0.0,
        ee_pose=primary_pose,
        gripper=fallback_gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=18,
    )
    route.selected_task = "open_microwave"
    route.cursor = len(primary_pose) - 1
    route.terminal_dwell_count = 11
    route.open_microwave_retry_count = 1
    route.open_microwave_rank2_path = fallback_path
    route.open_microwave_rank2_distance = 0.0123
    # The production seed85 path has no coarse object-center detection; rank-2
    # selection must therefore preserve the normal zero-translation fallback.
    route.open_microwave_initial_desired_grasp = None

    action, index = route.target(primary_pose[-1], 0.0)
    assert index == 0
    assert action[7] == 1.0
    assert route.selected.path == fallback_path
    assert route.open_microwave_rank2_fallback_used
    assert route.open_microwave_rank2_reset_active
    assert route.open_microwave_retry_count == 2
    assert not route.open_microwave_alignment_bypassed
    assert not route.open_microwave_alignment_active

    first_pose = fallback_pose[0].copy()
    first_pose[:3] += route._offset_for_index(0)
    route.target(first_pose, 1.0)
    assert not route.open_microwave_rank2_reset_active


def test_open_fridge_stage_recovery_default_off_and_train_clearance(tmp_path):
    def make(enabled):
        route = RLBenchTrajectoryRoute(
            tmp_path, ("open_fridge",), open_fridge_stage_recovery=enabled
        )
        pose = np.zeros((50, 7), dtype=np.float32)
        pose[:, 0] = np.linspace(0.30, 0.20, 50)
        pose[:, 2] = np.linspace(1.34, 1.25, 50)
        pose[:, 6] = 1.0
        route.selected = SelectedTrajectory(
            path=tmp_path / "episode0.npz", retrieval_distance=0.0,
            ee_pose=pose, gripper=np.r_[np.ones(30), np.zeros(20)].astype(np.float32),
            translation_offset=np.zeros(3, dtype=np.float32),
            final_translation_offset=np.zeros(3, dtype=np.float32),
            alignment_index=30, scene_yaw_delta=0.0,
        )
        route.selected_task = "open_fridge"
        route.cursor = 49
        route.terminal_dwell_count = 7
        return route, pose
    disabled, pose = make(False)
    disabled.target(pose[-1], 0.0)
    assert disabled.open_fridge_retry_phase is None
    route, pose = make(True)
    release, _ = route.target(pose[-1], 0.0)
    route.target(release[:7], 1.0)
    index = route.open_fridge_retry_index
    assert index < route.selected.alignment_index - 5
    target, replay_index = route.target(pose[index], 1.0)
    assert replay_index == index and target[7] == 1.0
    assert route.open_fridge_retry_phase is None


def test_open_fridge_stage_recovery_restores_pre_alignment_transform(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_fridge",), open_fridge_stage_recovery=True
    )
    pose = np.zeros((40, 7), dtype=np.float32); pose[:, 6] = 1.0
    aligned = np.asarray([0.03, -0.02, 0.0], dtype=np.float32)
    original = np.asarray([0.002, 0.001, 0.0], dtype=np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0, ee_pose=pose,
        gripper=np.r_[np.ones(20), np.zeros(20)].astype(np.float32),
        translation_offset=aligned, final_translation_offset=aligned.copy(),
        alignment_index=20, scene_yaw_delta=0.08,
    )
    route.selected_task = "open_fridge"; route.cursor = 39; route.terminal_dwell_count = 7
    route.open_fridge_original_transform = (original.copy(), original.copy(), 0.01)
    route.target(pose[-1] + np.r_[aligned, np.zeros(4)], 0.0)
    np.testing.assert_array_equal(route.selected.translation_offset, original)


def test_open_fridge_relative_stall_rebase_is_bounded_and_preserves_deltas(tmp_path):
    pose = np.zeros((8, 7), dtype=np.float32)
    pose[:, 0] = np.linspace(0.30, 0.16, len(pose))
    pose[:, 1] = np.linspace(0.42, 0.30, len(pose))
    pose[:, 6] = 1.0
    gripper = np.r_[np.ones(3), np.zeros(5)].astype(np.float32)
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_relative_stall_rebase=True,
        open_fridge_relative_stall_rebase_max_shift_m=0.05,
    )
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
        final_translation_offset=np.asarray([0.02, 0.0, 0.0], dtype=np.float32),
        alignment_index=3,
    )
    route.selected_task = "open_fridge"
    route.cursor = 5
    before_delta = (
        pose[6, :3] + route._offset_for_index(6)
        - pose[5, :3] - route._offset_for_index(5)
    )
    live = pose[5].copy()
    live[:3] = (
        pose[5, :3]
        + route._offset_for_index(5)
        + np.asarray([0.02, -0.01, 0.005], dtype=np.float32)
    )

    assert route.activate_open_fridge_relative_stall_rebase(live)
    np.testing.assert_allclose(
        pose[5, :3] + route._offset_for_index(5), live[:3], atol=1e-7
    )
    after_delta = (
        pose[6, :3] + route._offset_for_index(6)
        - pose[5, :3] - route._offset_for_index(5)
    )
    np.testing.assert_allclose(after_delta, before_delta, atol=1e-7)
    assert route.open_fridge_relative_stall_rebase_used
    assert route.open_fridge_relative_stall_rebase_count == 1
    assert not route.activate_open_fridge_relative_stall_rebase(live)

    disabled = RLBenchTrajectoryRoute(tmp_path, ("open_fridge",))
    disabled.selected = route.selected
    disabled.selected_task = "open_fridge"
    disabled.cursor = 5
    assert not disabled.activate_open_fridge_relative_stall_rebase(live)

    with pytest.raises(ValueError, match="relative stall rebase maximum shift"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("open_fridge",),
            open_fridge_relative_stall_rebase_max_shift_m=0.16,
        )
    with pytest.raises(ValueError, match="relative stall rebase maximum attempts"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("open_fridge",),
            open_fridge_relative_stall_rebase_max_attempts=0,
        )


def test_open_fridge_rank2_fallback_is_bounded_after_stage_recovery(tmp_path):
    task_root = tmp_path / "open_fridge" / "variation0"
    task_root.mkdir(parents=True)
    fallback_pose = np.zeros((40, 7), dtype=np.float32)
    fallback_pose[:, 0] = np.linspace(0.30, 0.10, 40)
    fallback_pose[:, 2] = np.linspace(1.34, 1.22, 40)
    fallback_pose[:, 6] = 1.0
    fallback_gripper = np.r_[np.ones(24), np.zeros(16)].astype(np.float32)
    fallback_path = task_root / "episode17.npz"
    np.savez(fallback_path, ee_pose=fallback_pose, gripper=fallback_gripper)

    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_stage_recovery=True,
        open_fridge_rank2_fallback=True,
    )
    primary_pose = fallback_pose.copy()
    route.selected = SelectedTrajectory(
        path=task_root / "episode1.npz",
        retrieval_distance=0.0,
        ee_pose=primary_pose,
        gripper=fallback_gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=24,
    )
    route.selected_task = "open_fridge"
    route.cursor = len(primary_pose) - 1
    route.terminal_dwell_count = 11
    route.open_fridge_retry_count = 1
    route.open_fridge_rank2_path = fallback_path
    route.open_fridge_rank2_distance = 0.0123
    route.open_fridge_initial_desired_grasp = None

    action, index = route.target(primary_pose[-1], 0.0)
    assert index == 0
    assert action[7] == 1.0
    assert route.selected.path == fallback_path
    assert route.open_fridge_rank2_fallback_used
    assert route.open_fridge_rank2_reset_active
    assert route.open_fridge_retry_count == 2
    assert not route.open_fridge_alignment_bypassed
    assert not route.open_fridge_alignment_active

    first_pose = fallback_pose[0].copy()
    first_pose[:3] += route._offset_for_index(0)
    route.target(first_pose, 1.0)
    assert not route.open_fridge_rank2_reset_active


def test_open_fridge_rank5_fallback_follows_unsuccessful_rank2(tmp_path):
    task_root = tmp_path / "open_fridge" / "variation0"
    task_root.mkdir(parents=True)
    rank2_pose = np.zeros((40, 7), dtype=np.float32)
    rank2_pose[:, 0] = np.linspace(0.30, 0.10, 40)
    rank2_pose[:, 2] = np.linspace(1.34, 1.22, 40)
    rank2_pose[:, 6] = 1.0
    rank5_pose = rank2_pose.copy()
    rank5_pose[:, 1] = 0.04
    gripper = np.r_[np.ones(24), np.zeros(16)].astype(np.float32)
    rank5_path = task_root / "episode29.npz"
    np.savez(rank5_path, ee_pose=rank5_pose, gripper=gripper)

    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_alignment=True,
        open_fridge_stage_recovery=True,
        open_fridge_rank2_fallback=True,
        open_fridge_rank5_fallback=True,
    )
    route.selected = SelectedTrajectory(
        path=task_root / "episode17.npz",
        retrieval_distance=0.01,
        ee_pose=rank2_pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=24,
    )
    route.selected_task = "open_fridge"
    route.cursor = len(rank2_pose) - 1
    route.terminal_dwell_count = 11
    route.open_fridge_retry_count = 2
    route.open_fridge_rank2_fallback_used = True
    route.open_fridge_rank5_path = rank5_path
    route.open_fridge_rank5_distance = 0.034

    action, index = route.target(rank2_pose[-1], 0.0)

    assert index == 0
    assert action[7] == 1.0
    assert route.selected.path == rank5_path
    assert route.open_fridge_rank5_fallback_used
    assert route.open_fridge_rank5_reset_active
    assert route.open_fridge_retry_count == 3

    route.target(rank5_pose[0], 1.0)
    assert not route.open_fridge_rank5_reset_active


def test_open_fridge_rank5_near_tie_gate_selects_sixth_route(tmp_path):
    task = "open_fridge"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    colours = (
        (240, 20, 20),
        (20, 240, 20),
        (20, 20, 240),
        (220, 180, 20),
        (180, 20, 220),
        (20, 180, 220),
    )
    for index, colour in enumerate(colours):
        _episode(task_root / f"episode{index}.npz", colour)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[2:8, 3:9] = colours[0]
    wrist = np.flip(image, axis=1).copy()
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        open_fridge_rank5_near_tie_margin=2.0,
    )
    features = route._task_features(task)
    query = initial_scene_feature(image, wrist, grid_size=8)
    expected_index = int(np.argsort(1.0 - features @ query)[5])

    selected = route.select(task, image, wrist)

    assert selected.path.name == f"episode{expected_index}.npz"


def test_open_fridge_rank5_near_tie_gate_is_default_off_and_validated(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("open_fridge",))
    assert route.open_fridge_rank5_near_tie_margin == 0.0
    with pytest.raises(ValueError, match="near-tie margin"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("open_fridge",),
            open_fridge_rank5_near_tie_margin=-0.01,
        )


def test_plug_low_distance_rank1_sparse_gate_is_default_off_and_validated(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("plug_charger_in_power_supply",)
    )
    assert route.plug_low_distance_rank1_threshold == 0.0
    with pytest.raises(ValueError, match="rank-1 threshold"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_low_distance_rank1_threshold=-0.01,
        )


def test_plug_terminal_extension_is_default_off_and_bounded(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("plug_charger_in_power_supply",))
    assert route.plug_terminal_extension_m == 0.0
    assert route.plug_insertion_dwell_steps == 4
    assert route.plug_insertion_position_threshold_m == 0.008
    assert route.plug_contact_margin_route_indices == frozenset()
    assert route.plug_zero_residual_retry is False
    train_bounded_search = RLBenchTrajectoryRoute(
        tmp_path,
        ("plug_charger_in_power_supply",),
        plug_insertion_wiggle_m=0.006,
    )
    assert train_bounded_search.plug_insertion_wiggle_m == pytest.approx(0.006)
    with pytest.raises(ValueError, match="plug terminal extension"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_terminal_extension_m=0.011,
        )
    with pytest.raises(ValueError, match="plug insertion dwell steps"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_insertion_dwell_steps=0,
        )
    with pytest.raises(ValueError, match="plug insertion position threshold"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_insertion_position_threshold_m=0.0004,
        )
    with pytest.raises(ValueError, match="plug insertion wiggle"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_insertion_wiggle_m=0.0121,
        )
    with pytest.raises(ValueError, match="route indices"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("plug_charger_in_power_supply",),
            plug_contact_margin_route_indices=(80,),
        )


def test_plug_zero_residual_retry_is_limited_to_configured_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("plug_charger_in_power_supply",),
        plug_contact_margin_route_indices=(47,),
        plug_zero_residual_retry=True,
    )
    pose = np.zeros((2, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode47.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=np.asarray([0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32),
        alignment_index=0,
    )
    assert route._active_plug_insertion_candidates()[0] == (0.0, 0.0, 0.0)
    route.selected = replace(route.selected, path=tmp_path / "episode48.npz")
    assert route._active_plug_insertion_candidates()[0] != (0.0, 0.0, 0.0)


def test_plug_insertion_position_threshold_is_limited_to_configured_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("plug_charger_in_power_supply",),
        plug_insertion_position_threshold_m=0.002,
        plug_contact_margin_route_indices=(47,),
    )
    pose = np.zeros((2, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    route.selected_task = "plug_charger_in_power_supply"
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode47.npz",
        retrieval_distance=0.0,
        ee_pose=pose,
        gripper=np.asarray([0, 1], np.float32),
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32),
        alignment_index=0,
    )
    assert route._active_plug_insertion_position_threshold() == 0.002
    np.testing.assert_allclose(
        route._active_plug_endpoint_delta(tmp_path / "episode47.npz"),
        np.zeros(3, dtype=np.float32),
    )
    route.selected = replace(route.selected, path=tmp_path / "episode48.npz")
    assert route._active_plug_insertion_position_threshold() == 0.008


def test_plug_endpoint_delta_is_limited_to_configured_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("plug_charger_in_power_supply",),
        plug_endpoint_delta=(0.001, -0.002, 0.003),
        plug_endpoint_rpy_delta=(0.01, 0.0, 0.0),
        plug_contact_margin_route_indices=(47,),
    )
    np.testing.assert_allclose(
        route._active_plug_endpoint_delta(tmp_path / "episode47.npz"),
        np.asarray([0.001, -0.002, 0.003], dtype=np.float32),
    )
    np.testing.assert_allclose(
        route._active_plug_endpoint_delta(tmp_path / "episode48.npz"),
        np.zeros(3, dtype=np.float32),
    )
    assert not np.allclose(
        route._active_plug_endpoint_rotation_delta(tmp_path / "episode47.npz"),
        np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        route._active_plug_endpoint_rotation_delta(tmp_path / "episode48.npz"),
        np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )


def test_slide_low_distance_rank2_sparse_gate_selects_third_route(tmp_path):
    task = "slide_cabinet_open"
    task_root = tmp_path / task / "variation1"
    task_root.mkdir(parents=True)
    colours = ((220, 20, 20), (20, 220, 20), (20, 20, 220))
    for index, colour in enumerate(colours):
        _episode(task_root / f"episode{index}.npz", colour)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[2:8, 3:9] = colours[0]
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        slide_low_distance_rank2_threshold=1e-6,
    )
    features = route._task_features(task)
    wrist = np.flip(image, axis=1).copy()
    query = initial_scene_feature(image, wrist, grid_size=8)
    expected_index = int(np.argsort(1.0 - features @ query)[2])

    selected = route.select(task, image, wrist)

    assert selected.path.name == f"episode{expected_index}.npz"
    assert route.alternate_paths[0] == selected.path


def test_slide_rank1_initial_route_gate_changes_only_masked_route(tmp_path):
    task = "slide_cabinet_open"
    task_root = tmp_path / task / "variation1"
    task_root.mkdir(parents=True)
    colours = ((220, 20, 20), (20, 220, 20), (20, 20, 220))
    for index, colour in enumerate(colours):
        _episode(task_root / f"episode{index}.npz", colour)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[2:8, 3:9] = colours[0]
    wrist = np.flip(image, axis=1).copy()
    features = RLBenchTrajectoryRoute(
        tmp_path, (task,), grid_size=8
    )._task_features(task)
    query = initial_scene_feature(image, wrist, grid_size=8)
    ranking = np.argsort(1.0 - features @ query)
    initial_index = int(ranking[0])
    expected_rank1_index = int(ranking[1])
    sparse = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        slide_rank1_initial_route_indices=(initial_index,),
    )
    unmasked = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        slide_rank1_initial_route_indices=(expected_rank1_index,),
    )

    assert (
        sparse.select(task, image, wrist).path.name
        == f"episode{expected_rank1_index}.npz"
    )
    assert unmasked.select(task, image, wrist).path.name == f"episode{initial_index}.npz"


def test_slide_low_distance_rank2_sparse_gate_is_default_off_and_validated(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("slide_cabinet_open",))
    assert route.slide_low_distance_rank2_threshold == 0.0
    assert route.slide_rank1_initial_route_indices == frozenset()
    assert route.slide_pull_position_only_route_indices == frozenset()
    assert route.slide_broad_handle_route_indices == frozenset()
    assert route.slide_broad_handle_grasp_reference_index == -1
    assert route.slide_pull_locked_orientation is None
    with pytest.raises(ValueError, match="rank-2 threshold"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_low_distance_rank2_threshold=-0.01,
        )
    with pytest.raises(ValueError, match="rank-1 initial route indices"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_rank1_initial_route_indices=(80,),
        )
    with pytest.raises(ValueError, match="pull-position-only route indices"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_pull_position_only_route_indices=(80,),
        )
    with pytest.raises(ValueError, match="broad-handle route indices"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_broad_handle_route_indices=(80,),
        )
    with pytest.raises(ValueError, match="broad-handle grasp reference"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("slide_cabinet_open",),
            slide_broad_handle_grasp_reference_index=80,
        )


def test_slide_pull_position_only_is_limited_to_configured_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_pull_position_only_route_indices=(54,),
    )
    assert route._slide_pull_position_only_active(tmp_path / "episode54.npz")
    assert not route._slide_pull_position_only_active(tmp_path / "episode53.npz")


def test_slide_broad_handle_is_limited_to_configured_route(tmp_path):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("slide_cabinet_open",),
        slide_broad_handle_route_indices=(54,),
    )
    assert route._slide_broad_handle_active(tmp_path / "episode54.npz")
    assert not route._slide_broad_handle_active(tmp_path / "episode53.npz")


def test_generic_contact_dwell_holds_first_closed_pose(tmp_path):
    task_root = tmp_path / "take_umbrella_out_of_umbrella_stand" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode0.npz", (20, 40, 80))
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("take_umbrella_out_of_umbrella_stand",),
        grid_size=8,
        contact_dwells=True,
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    selected = route.select("take_umbrella_out_of_umbrella_stand", image, image)
    route.cursor = selected.alignment_index
    pose = selected.ee_pose[selected.alignment_index]
    indices = [route.target(pose, 0.0, lookahead=1)[1] for _ in range(3)]
    assert indices == [selected.alignment_index] * 3
    assert not route.grasp_dwell_complete
    route.target(pose, 0.0, lookahead=1)
    assert route.grasp_dwell_complete


def _put_guard_route(
    tmp_path: Path, *, height_calibration: bool = False
) -> tuple[RLBenchTrajectoryRoute, np.ndarray]:
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for episode_index in range(8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    _umbrella_episode(task_root / "episode80.npz", endpoint_shift=50.0)
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        max_train_episode_index=89,
        grid_size=8,
        put_release_guard=True,
        put_release_height_calibration=height_calibration,
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    wrist = np.full_like(image, (150, 120, 60))
    wrist[6:12, 4:8] = 68
    route.select(task, image, wrist, front_points=_umbrella_query_points())
    return route, wrist


def test_put_release_stats_exclude_episode80_and_align_front_stand(tmp_path):
    route, _ = _put_guard_route(tmp_path)
    stats = route._task_umbrella_release_stats(
        "put_umbrella_in_umbrella_stand"
    )
    assert stats.episodes == 8
    assert route.selected is not None
    assert route.selected.path.name != "episode80.npz"
    assert abs(float(route.selected.final_translation_offset[0])) < 1e-5


def test_put_release_guard_requires_wrist_z_and_stability(tmp_path):
    route, wrist = _put_guard_route(tmp_path)
    assert route.selected is not None
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    pose = route.selected.ee_pose[insertion].copy()
    pose[:3] += route._offset_for_index(insertion)
    route.cursor = len(route.selected.ee_pose) - 1
    first, _ = route.target(pose, 0.0, wrist_rgb=wrist)
    second, _ = route.target(pose, 0.0, wrist_rgb=wrist)
    third, _ = route.target(pose, 0.0, wrist_rgb=wrist)
    assert first[7] == second[7] == 0.0
    assert third[7] == 1.0
    assert np.isclose(third[2] - pose[2], 0.0015, atol=1e-7)
    assert float(np.linalg.norm(third[:3] - pose[:3])) >= 0.001


def test_put_release_guard_allows_opt_in_settled_pose_fallback(tmp_path):
    route, _ = _put_guard_route(tmp_path)
    route.put_release_settled_pose_fallback = True
    assert route.selected is not None
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    pose = route.selected.ee_pose[insertion].copy()
    pose[:3] += route._offset_for_index(insertion)
    route.cursor = len(route.selected.ee_pose) - 1
    missing_signature = np.full((12, 12, 3), 220, dtype=np.uint8)

    released = None
    for _ in range(route.put_guard_stable_steps + 1):
        released, _ = route.target(pose, 0.0, wrist_rgb=missing_signature)
        if released[7] == 1.0:
            break

    assert route.put_guard_closed_observed
    assert route.put_guard_release_authorized
    assert released is not None and released[7] == 1.0


def test_put_settled_pose_fallback_respects_train_route_mask(tmp_path):
    route, _ = _put_guard_route(tmp_path)
    assert route.selected is not None
    selected_index = int(route.selected.path.stem[len("episode"):])
    route.put_release_settled_pose_fallback = True
    route.put_release_settled_pose_fallback_route_indices = frozenset(
        {selected_index + 1}
    )
    assert route._put_settled_pose_fallback_active() is False
    route.put_release_settled_pose_fallback_route_indices = frozenset(
        {selected_index}
    )
    assert route._put_settled_pose_fallback_active() is True


def test_put_release_guard_descends_then_runs_finite_xy_search(tmp_path):
    route, _ = _put_guard_route(tmp_path)
    assert route.selected is not None
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    nominal = route.selected.ee_pose[insertion].copy()
    nominal[:3] += route._offset_for_index(insertion)
    route.cursor = len(route.selected.ee_pose) - 1
    missing_signature = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)

    high = nominal.copy()
    high[2] += 0.020
    descent, _ = route.target(high, 0.0, wrist_rgb=missing_signature)
    assert descent[7] == 0.0
    assert np.isclose(descent[2], high[2] - 0.004)

    current = nominal.copy()
    observed_offsets = []
    for _ in range(100):
        target, _ = route.target(current, 0.0, wrist_rgb=missing_signature)
        assert target[7] == 0.0
        observed_offsets.append(target[:2] - nominal[:2])
        current = target[:7].copy()
        if route.put_guard_rewind_count >= 1:
            break
    assert route.put_guard_rewind_count == 1
    assert route.cursor < insertion
    assert max(float(np.linalg.norm(value)) for value in observed_offsets) <= 0.022


def test_put_contact_insertion_search_arms_on_stall_and_accepts_observed_entry(
    tmp_path,
):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_grasp_transform_compensation = np.asarray(
        [-0.040815, -0.028306, -0.073352], np.float32
    )
    route.put_contact_insertion_search = True
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    current = route.selected.ee_pose[insertion].copy()
    current[:3] += route._offset_for_index(insertion)
    route.put_visual_insertion_xy = current[:2].copy()
    route.put_visual_insertion_z = float(current[2] - 0.030)
    requested_open = np.concatenate([current, [1.0]]).astype(np.float32)

    for _ in range(10):
        guarded = route._apply_put_release_guard(
            requested_open, insertion, current, 0.0, wrist, 4, 4
        )
        if route.put_contact_search_active:
            break
    assert route.put_contact_search_active
    assert route.put_contact_search_origin_xy is not None
    assert route.put_contact_search_contact_z is not None
    assert guarded[7] == 0.0
    assert 0.0 < float(np.linalg.norm(guarded[:2] - current[:2])) <= 0.00251

    candidate = route.put_contact_search_origin_xy + route._put_contact_search_offsets()[0]
    entered = current.copy()
    entered[:2] = candidate
    entered[2] = route.put_contact_search_contact_z - 0.007
    guarded = route._apply_put_release_guard(
        requested_open, insertion, entered, 0.0, wrist, 4, 4
    )
    assert not route.put_contact_search_active
    np.testing.assert_allclose(route.put_visual_insertion_xy, candidate, atol=1e-7)
    assert guarded[7] == 0.0
    assert guarded[2] < entered[2]


def test_put_release_height_uses_train_global_ee_height_and_blocks_early_open(
    tmp_path,
):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    stats = route._task_umbrella_release_stats("put_umbrella_in_umbrella_stand")
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    pose = route.selected.ee_pose[insertion].copy()
    pose[:3] += route._offset_for_index(insertion)
    assert route.put_release_height_active
    assert route.put_release_height_rejection is None
    assert np.isclose(pose[2], stats.release_z_median, atol=1e-7)
    route.cursor = len(route.selected.ee_pose) - 1
    early = pose.copy()
    early[2] -= 0.0064
    for _ in range(route.put_guard_stable_steps + 2):
        guarded, _ = route.target(early, 0.0, wrist_rgb=wrist)
        assert guarded[7] == 0.0
    assert not route.put_guard_release_authorized


def test_put_release_height_fails_closed_on_ood_stand_depth(tmp_path):
    route, wrist = _put_guard_route(tmp_path, height_calibration=True)
    assert route.selected is not None
    route.put_release_height_active = False
    route.put_release_height_rejection = "stand_z_ood"
    release = np.flatnonzero(
        (route.selected.gripper[:-1] < 0.5)
        & (route.selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    pose = route.selected.ee_pose[insertion].copy()
    pose[:3] += route._offset_for_index(insertion)
    route.cursor = len(route.selected.ee_pose) - 1
    for _ in range(route.put_guard_stable_steps + 2):
        guarded, _ = route.target(pose, 0.0, wrist_rgb=wrist)
        assert guarded[7] == 0.0
    assert not route.put_guard_release_authorized


def test_put_release_matched_geometry_preserves_selected_train_xy(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _umbrella_episode(task_root / "episode0.npz", endpoint_shift=0.015)
    for episode_index in range(1, 8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        put_release_guard=True,
        put_release_height_calibration=True,
        put_release_matched_geometry=True,
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    wrist = np.full_like(image, (150, 120, 60))
    wrist[6:12, 4:8] = 68
    selected = route.select(
        task, image, wrist, front_points=_umbrella_query_points()
    )
    stats = route._task_umbrella_release_stats(task)
    assert selected.path.name == "episode0.npz"
    assert route.put_release_geometry_active
    assert route.put_release_geometry_rejection is None
    local = stats.stand_to_release_offsets[stats.episode_indices == 0][0]
    assert abs(float(local[0] - stats.stand_to_release_offset[0])) > 0.01
    assert abs(float(selected.final_translation_offset[0])) < 1e-5


def test_put_release_matched_geometry_fails_closed_for_route_offset_ood(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    _umbrella_episode(task_root / "episode0.npz", endpoint_shift=0.50)
    for episode_index in range(1, 8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        put_release_guard=True,
        put_release_height_calibration=True,
        put_release_matched_geometry=True,
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    wrist = image.copy()
    wrist[6:12, 4:8] = 68
    selected = route.select(
        task, image, wrist, front_points=_umbrella_query_points()
    )
    assert selected.path.name == "episode0.npz"
    assert not route.put_release_geometry_active
    assert route.put_release_geometry_rejection == "endpoint_shift_ood"
    release = np.flatnonzero(
        (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    pose = selected.ee_pose[insertion].copy()
    route.cursor = len(selected.ee_pose) - 1
    for _ in range(route.put_guard_stable_steps + 2):
        guarded, _ = route.target(pose, 0.0, wrist_rgb=wrist)
        assert guarded[7] == 0.0
    assert not route.put_guard_release_authorized


def test_put_grasp_transform_compensation_inserts_in_bounded_3d_steps(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for episode_index in range(8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    compensation = np.asarray([-0.040815, -0.028306, -0.073352], dtype=np.float32)
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        put_release_guard=True,
        put_release_height_calibration=True,
        put_release_matched_geometry=True,
        put_grasp_transform_compensation=tuple(compensation),
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    wrist = np.full_like(image, (150, 120, 60))
    wrist[6:12, 4:8] = 68
    selected = route.select(task, image, wrist, front_points=_umbrella_query_points())
    release = np.flatnonzero(
        (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    nominal = selected.ee_pose[insertion].copy()
    nominal[:3] += route._offset_for_index(insertion)
    corrected = nominal.copy()
    corrected[:3] += compensation
    route.cursor = len(selected.ee_pose) - 1

    current = nominal.copy()
    for _ in range(40):
        guarded, _ = route.target(current, 0.0, wrist_rgb=wrist)
        step = float(np.linalg.norm(guarded[:3] - current[:3]))
        assert np.isfinite(guarded).all()
        assert step <= 0.00401
        assert guarded[7] == 0.0
        current = guarded[:7].copy()
        if np.linalg.norm(current[:3] - corrected[:3]) <= 1e-5:
            break
    assert np.allclose(current[:3], corrected[:3], atol=1e-5)
    released = None
    for _ in range(route.put_guard_stable_steps + 2):
        released, _ = route.target(current, 0.0, wrist_rgb=wrist)
        if released[7] == 1.0:
            break
    assert released is not None and released[7] == 1.0
    assert route.put_guard_release_authorized


def test_put_grasp_transform_compensation_rejects_nonfinite_and_ood(tmp_path):
    task_root = tmp_path / "put_umbrella_in_umbrella_stand" / "variation0"
    task_root.mkdir(parents=True)
    with pytest.raises(ValueError, match="must be finite"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("put_umbrella_in_umbrella_stand",),
            put_grasp_transform_compensation=(np.nan, 0.0, 0.0),
        )
    with pytest.raises(ValueError, match="safe train-calibrated envelope"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("put_umbrella_in_umbrella_stand",),
            put_grasp_transform_compensation=(-0.07, 0.0, -0.02),
        )


def test_put_first_release_is_blocked_until_closed_grasp_observed(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for episode_index in range(8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    route = RLBenchTrajectoryRoute(
        tmp_path,
        (task,),
        grid_size=8,
        put_release_guard=True,
        put_release_height_calibration=True,
        put_release_matched_geometry=True,
        put_grasp_transform_compensation=(-0.040815, -0.028306, -0.073352),
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    wrist = np.full_like(image, (150, 120, 60))
    wrist[6:12, 4:8] = 68
    selected = route.select(task, image, wrist, front_points=_umbrella_query_points())
    release = np.flatnonzero(
        (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    current = selected.ee_pose[insertion].copy()
    current[:3] += route._offset_for_index(insertion)
    route.cursor = len(selected.ee_pose) - 1

    # Regression for Phase269: an open observation at the first release target
    # must not be mistaken for evidence that release was already authorized.
    for _ in range(route.put_guard_stable_steps + 2):
        guarded, _ = route.target(current, 1.0, wrist_rgb=wrist)
        assert guarded[7] == 0.0
        assert float(np.linalg.norm(guarded[:3] - current[:3])) <= 0.00401
        assert not route.put_guard_release_authorized
        current = guarded[:7].copy()
    assert not route.put_guard_closed_observed

    route.target(current, 0.0, wrist_rgb=wrist)
    assert route.put_guard_closed_observed


def test_put_compensated_pose_releases_without_legacy_wrist_signature(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    task_root = tmp_path / task / "variation0"
    task_root.mkdir(parents=True)
    for episode_index in range(8):
        _umbrella_episode(task_root / f"episode{episode_index}.npz")
    compensation = np.asarray([-0.040815, -0.028306, -0.073352], np.float32)
    route = RLBenchTrajectoryRoute(
        tmp_path, (task,), grid_size=8, put_release_guard=True,
        put_release_height_calibration=True, put_release_matched_geometry=True,
        put_grasp_transform_compensation=tuple(compensation),
    )
    image = np.full((12, 12, 3), (150, 120, 60), dtype=np.uint8)
    image[5:12, 4:8] = 68
    trained_wrist = np.full_like(image, (150, 120, 60))
    trained_wrist[6:12, 4:8] = 68
    selected = route.select(task, image, trained_wrist, front_points=_umbrella_query_points())
    release = np.flatnonzero(
        (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
    )
    insertion = int(release[0])
    corrected = selected.ee_pose[insertion].copy()
    corrected[:3] += route._offset_for_index(insertion) + compensation
    route.cursor = len(selected.ee_pose) - 1
    missing_signature = np.full_like(image, 220)
    result = None
    for _ in range(route.put_guard_stable_steps + 2):
        result, _ = route.target(corrected, 0.0, wrist_rgb=missing_signature)
        if result[7] == 1.0:
            break
    assert route.put_guard_closed_observed
    assert route.put_guard_release_authorized
    assert result is not None and result[7] == 1.0


def test_route_reset_clears_episode_and_cursor(tmp_path):
    task_root = tmp_path / "open_microwave" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode2.npz", (20, 40, 80))
    route = RLBenchTrajectoryRoute(tmp_path, ("open_microwave",), grid_size=8)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    route.select("open_microwave", image, image)
    route.cursor = 4
    route.reset()
    assert route.selected is None
    assert route.cursor == 0


def test_route_holds_final_target_without_empty_search(tmp_path):
    task_root = tmp_path / "plug_charger_in_power_supply" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode1.npz", (120, 30, 10))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("plug_charger_in_power_supply",), grid_size=8
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    route.select("plug_charger_in_power_supply", image, image)
    route.cursor = len(route.selected.ee_pose) + 20
    pose = np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    first, first_index = route.target(pose, 0.0)
    second, second_index = route.target(pose, 0.0)
    assert first_index == second_index == len(route.selected.ee_pose) - 1
    np.testing.assert_array_equal(first, second)


def test_optional_terminal_rewind_replays_final_approach(tmp_path):
    task_root = tmp_path / "open_box" / "variation0"
    task_root.mkdir(parents=True)
    _episode(task_root / "episode1.npz", (120, 30, 10))
    route = RLBenchTrajectoryRoute(
        tmp_path, ("open_box",), grid_size=8, terminal_rewind_after=2
    )
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    route.select("open_box", image, image)
    route.cursor = len(route.selected.ee_pose) - 1
    pose = np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    _, first_index = route.target(pose, 0.0)
    _, second_index = route.target(pose, 0.0)
    _, rewind_index = route.target(pose, 0.0)
    assert first_index == second_index == len(route.selected.ee_pose) - 1
    assert rewind_index < first_index


def test_route_progress_uses_aligned_candidate_positions(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("plug_charger_in_power_supply",))
    poses = np.zeros((4, 7), dtype=np.float32)
    poses[:, 0] = np.arange(4, dtype=np.float32)
    poses[:, 6] = 1.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=np.ones(4, dtype=np.float32),
        translation_offset=np.asarray([-1.5, 0.0, 0.0], dtype=np.float32),
        final_translation_offset=np.asarray([-1.5, 0.0, 0.0], dtype=np.float32),
        alignment_index=3,
    )
    current = np.asarray([1.0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    _, index = route.target(current, 1.0, lookahead=1)
    assert index == 3


def test_front_rgbd_regrasp_probe_covers_skipped_post_grasp_window(tmp_path):
    route = RLBenchTrajectoryRoute(tmp_path, ("plug_charger_in_power_supply",))
    poses = np.zeros((100, 7), dtype=np.float32)
    poses[:, 6] = 1.0
    gripper = np.ones(100, dtype=np.float32)
    gripper[20:80] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=20,
        final_orientation=np.asarray([0, 0, 0, 1], dtype=np.float32),
    )
    route.cursor = 50
    route.grasp_dwell_complete = True
    route.plug_grasp_offset = np.zeros(3, dtype=np.float32)
    route.plug_initial_center = np.asarray([0.10, 0.20, 0.80], dtype=np.float32)
    front_rgb = np.full((12, 12, 3), 180, dtype=np.uint8)
    front_rgb[4:7, 5:8] = 10
    front_points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    front_points[4:7, 5:8] = route.plug_initial_center
    current_pose = np.asarray([0.30, 0.20, 1.00, 0, 0, 0, 1], dtype=np.float32)
    assert route.maybe_recover_failed_plug_grasp(
        front_rgb,
        None,
        current_pose,
        front_rgb,
        front_points,
    )
    assert route.plug_retry_count == 1
    assert route.cursor == 6
    assert route.plug_recovery_phase == "open"
    opened, _ = route.target(current_pose, 0.0, lookahead=4)
    assert opened[7] == 1.0
    assert route.plug_recovery_phase == "open"
    opened, _ = route.target(current_pose, 1.0, lookahead=4)
    assert opened[7] == 1.0
    assert route.plug_recovery_phase == "approach"


def _carry_presence_route(tmp_path, enabled=True):
    route = RLBenchTrajectoryRoute(
        tmp_path, ("plug_charger_in_power_supply",),
        plug_carry_presence_regrasp=enabled,
    )
    poses = np.zeros((40, 7), dtype=np.float32); poses[:, 6] = 1.0
    gripper = np.ones(40, dtype=np.float32); gripper[5:30] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz", retrieval_distance=0.0,
        ee_pose=poses, gripper=gripper,
        translation_offset=np.zeros(3, np.float32),
        final_translation_offset=np.zeros(3, np.float32), alignment_index=5,
        final_orientation=np.asarray([0, 0, 0, 1], np.float32),
    )
    route.selected_task = "plug_charger_in_power_supply"
    route.grasp_dwell_complete = True; route.cursor = 15
    route.plug_grasp_offset = np.zeros(3, np.float32)
    route.plug_initial_center = np.asarray([0.10, 0.20, 0.80], np.float32)
    return route


def _carry_presence_observation(route, include_held=False):
    white = np.full((12, 12, 3), 180, np.uint8)
    wrist_rgb = white.copy()
    wrist_points = np.full((12, 12, 3), np.nan, np.float32)
    pose = np.asarray([0.30, 0.20, 1.00, 0, 0, 0, 1], np.float32)
    if include_held:
        wrist_rgb[4:7, 5:8] = 10
        wrist_points[4:7, 5:8] = pose[:3] + np.asarray([0.03, 0, 0])
    front_rgb = white.copy(); front_rgb[4:7, 5:8] = 10
    front_points = np.full((12, 12, 3), np.nan, np.float32)
    front_points[4:7, 5:8] = route.plug_initial_center
    return wrist_rgb, wrist_points, pose, front_rgb, front_points


def test_plug_carry_presence_regrasps_after_two_affirmative_absences(tmp_path):
    route = _carry_presence_route(tmp_path)
    observation = _carry_presence_observation(route)
    assert not route.maybe_recover_failed_plug_grasp(
        *observation, current_gripper=0.0
    )
    assert route.plug_carry_absence_count == 1
    assert route.maybe_recover_failed_plug_grasp(
        *observation, current_gripper=0.0
    )
    assert route.plug_carry_regrasp_count == 1
    assert route.plug_recovery_phase == "open" and route.cursor == 0


def test_plug_carry_presence_uncertain_detection_fails_closed(tmp_path):
    route = _carry_presence_route(tmp_path)
    observation = _carry_presence_observation(route, include_held=True)
    for _ in range(4):
        assert not route.maybe_recover_failed_plug_grasp(
            *observation, current_gripper=0.0
        )
    assert route.plug_carry_absence_count == 0
    assert route.plug_carry_regrasp_count == 0


def test_plug_carry_presence_is_opt_in_and_one_shot(tmp_path):
    disabled = _carry_presence_route(tmp_path, enabled=False)
    disabled.plug_retry_count = 5
    observation = _carry_presence_observation(disabled)
    for _ in range(3):
        assert not disabled.maybe_recover_failed_plug_grasp(
            *observation, current_gripper=0.0
        )
    assert disabled.plug_carry_regrasp_count == 0
    route = _carry_presence_route(tmp_path); route.plug_carry_regrasp_count = 1
    observation = _carry_presence_observation(route)
    for _ in range(3):
        assert not route.maybe_recover_failed_plug_grasp(
            *observation, current_gripper=0.0
        )
    assert route.plug_carry_regrasp_count == 1


def _terminal_diagnostic_observation():
    rgb = np.full((12, 12, 3), 20, dtype=np.uint8)
    points = np.full((12, 12, 3), np.nan, dtype=np.float32)
    rgb[2:5, 2:5] = 170
    points[2:5, 2:5] = np.asarray([0.31, 0.20, 0.98], np.float32)
    points[7:10, 7:10] = np.asarray([0.30, 0.20, 0.97], np.float32)
    return rgb, points


def test_plug_terminal_rgbd_diagnostics_logs_compact_policy_metrics(tmp_path, capsys):
    route = _blocked_plug_route(tmp_path)
    route.plug_terminal_rgbd_diagnostics = True
    route.plug_initial_socket_center = np.asarray([0.31, 0.20, 0.98], np.float32)
    route.cursor = 29
    rgb, points = _terminal_diagnostic_observation()
    pose = np.asarray([0.30, 0.20, 0.97, 0, 0, 0, 1], np.float32)
    route.log_plug_terminal_rgbd_diagnostics(42, pose, 0.0, rgb, points, rgb, points)
    output = capsys.readouterr().out
    for field in ("timestamp_s", "policy_step", "route_cursor", "ee_pose", "gripper",
                  "xyz", "count", "confidence", "initial_reference_distance_m",
                  "ee_distance_m"):
        assert field in output


def test_plug_terminal_rgbd_diagnostics_is_action_neutral(tmp_path):
    (tmp_path / "disabled").mkdir(); (tmp_path / "enabled").mkdir()
    disabled = _blocked_plug_route(tmp_path / "disabled")
    enabled = _blocked_plug_route(tmp_path / "enabled")
    enabled.plug_terminal_rgbd_diagnostics = True
    enabled.plug_initial_socket_center = np.asarray([0.31, 0.20, 0.98], np.float32)
    rgb, points = _terminal_diagnostic_observation()
    pose = enabled.selected.ee_pose[29].copy()
    enabled.log_plug_terminal_rgbd_diagnostics(7, pose, 0.0, rgb, points, rgb, points)
    enabled_action, enabled_index = enabled.target(pose, 0.0, lookahead=4)
    disabled_action, disabled_index = disabled.target(pose, 0.0, lookahead=4)
    np.testing.assert_array_equal(enabled_action, disabled_action)
    assert enabled_index == disabled_index


def test_plug_terminal_rgbd_diagnostics_is_default_off(tmp_path, capsys):
    route = _blocked_plug_route(tmp_path)
    route.plug_initial_socket_center = np.asarray([0.31, 0.20, 0.98], np.float32)
    rgb, points = _terminal_diagnostic_observation()
    route.log_plug_terminal_rgbd_diagnostics(
        1, route.selected.ee_pose[29], 0.0, rgb, points, rgb, points)
    assert capsys.readouterr().out == ""


def _blocked_plug_route(tmp_path, enabled=True):
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("plug_charger_in_power_supply",),
        plug_insertion_search=enabled,
    )
    poses = np.zeros((40, 7), dtype=np.float32)
    poses[:, 1] = np.linspace(0.0, 0.12, len(poses), dtype=np.float32)
    poses[:, 6] = 1.0
    gripper = np.ones(40, dtype=np.float32)
    gripper[5:30] = 0.0
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=5,
        final_orientation=np.asarray([0, 0, 0, 1], dtype=np.float32),
    )
    route.selected_task = "plug_charger_in_power_supply"
    route.grasp_dwell_complete = True
    route.cursor = 28
    return route


def test_plug_insertion_search_retracts_after_observed_block(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    blocked = endpoint.copy()
    blocked[1] -= 0.04
    action = None
    for _ in range(8):
        action, index = route.target(blocked, 0.0, lookahead=4)
    assert index == insertion
    assert action[7] == 0.0
    assert route.plug_insertion_search_phase == "retract"
    assert route.plug_insertion_search_index == 0
    np.testing.assert_allclose(
        route.selected.final_translation_offset,
        [-0.0025, 0.0, 0.0],
        atol=1e-6,
    )
    assert action[1] < blocked[1] - 0.014
    assert float(np.linalg.norm(action[:3] - blocked[:3])) <= 0.0151


def test_plug_insertion_search_reapproaches_then_releases_nonzero(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    blocked = route.selected.ee_pose[insertion].copy()
    blocked[1] -= 0.04
    for _ in range(8):
        retract, _ = route.target(blocked, 0.0, lookahead=4)
    reached_retract = retract[:7].copy()
    for _ in range(6):
        approach, _ = route.target(reached_retract, 0.0, lookahead=4)
        reached_retract = approach[:7].copy()
        if route.plug_insertion_search_phase == "approach":
            break
    assert route.plug_insertion_search_phase == "approach"
    assert approach[7] == 0.0
    reached = approach[:7].copy()
    for _ in range(10):
        reached_action, _ = route.target(reached, 0.0, lookahead=4)
        reached = reached_action[:7].copy()
        if route.plug_insertion_search_phase == "release":
            break
    assert route.plug_insertion_search_phase == "release"
    release, _ = route.target(reached, 0.0, lookahead=4)
    assert route.plug_insertion_search_phase == "release"
    assert release[7] == 1.0
    assert float(np.linalg.norm(release[:3] - reached[:3])) >= 0.0014


def test_plug_insertion_search_regrasps_after_failed_nominal_release(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    route.cursor = insertion
    route.insertion_dwell_complete = True

    close, index = route.target(endpoint, 1.0, lookahead=4)

    assert index == insertion
    assert close[7] == 0.0
    assert route.plug_insertion_search_phase == "regrasp"
    assert route.plug_insertion_search_index == 0
    assert np.all(np.isfinite(close))
    displacement = float(np.linalg.norm(close[:3] - endpoint[:3]))
    assert 0.0014 <= displacement <= 0.0016

    route.target(endpoint, 0.0, lookahead=4)
    route.target(endpoint, 0.0, lookahead=4)
    assert route.plug_insertion_search_phase == "retract"
    retract, index = route.target(endpoint, 0.0, lookahead=4)
    assert index == insertion
    assert retract[7] == 0.0
    assert retract[1] < endpoint[1] - 0.014


def test_plug_insertion_search_does_not_preempt_nominal_release(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    route.cursor = insertion
    route.insertion_dwell_complete = True

    release, index = route.target(endpoint, 0.0, lookahead=4)

    assert index == insertion
    assert release[7] == 1.0
    assert route.plug_insertion_search_phase is None
    assert route.plug_insertion_search_index == -1


def test_plug_insertion_search_regrasps_before_next_candidate(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    route.cursor = insertion
    route.plug_insertion_search_index = 0
    route.plug_insertion_search_phase = "release"
    route.plug_insertion_direction = np.asarray([0.0, 1.0, 0.0], np.float32)
    route.plug_insertion_lateral = np.asarray([-1.0, 0.0, 0.0], np.float32)
    route.plug_insertion_vertical = np.asarray([0.0, 0.0, 1.0], np.float32)
    route.plug_insertion_base_offset = np.zeros(3, np.float32)
    route.plug_insertion_base_orientation = np.asarray(
        [0.0, 0.0, 0.0, 1.0], np.float32
    )

    close, index = route.target(endpoint, 1.0, lookahead=4)

    assert index == insertion
    assert close[7] == 0.0
    assert route.plug_insertion_search_phase == "regrasp"
    assert route.plug_insertion_search_index == 1


def test_plug_insertion_search_bounds_unobserved_regrasp(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    route.cursor = insertion
    route.insertion_dwell_complete = True
    route.target(endpoint, 1.0, lookahead=4)

    for _ in range(8):
        action, index = route.target(endpoint, 1.0, lookahead=4)

    assert index == insertion
    assert action[7] == 0.0
    assert route.plug_insertion_search_phase == "exhausted"
    assert route.plug_insertion_search_index == 0


def test_plug_search_safe_pose_nudges_zero_length_and_bounds_step():
    current = np.asarray([0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0], np.float32)
    nudged = RLBenchTrajectoryRoute._safe_plug_search_pose(
        current, current, np.asarray([0.0, -1.0, 0.0], np.float32)
    )
    assert np.all(np.isfinite(nudged))
    np.testing.assert_allclose(nudged[:3], [0.1, 0.1985, 0.9], atol=1e-7)

    distant = current.copy()
    distant[0] += 0.20
    bounded = RLBenchTrajectoryRoute._safe_plug_search_pose(
        distant, current, np.asarray([1.0, 0.0, 0.0], np.float32)
    )
    distance = float(np.linalg.norm(bounded[:3] - current[:3]))
    assert 0.0149 <= distance <= 0.0151


def test_plug_search_safe_pose_rejects_nonfinite_target():
    current = np.asarray([0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0], np.float32)
    invalid = current.copy()
    invalid[2] = np.nan
    assert RLBenchTrajectoryRoute._safe_plug_search_pose(
        invalid, current, np.asarray([0.0, 0.0, 1.0], np.float32)
    ) is None


def test_plug_insertion_search_reuses_last_finite_pose(tmp_path):
    route = _blocked_plug_route(tmp_path)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    route.cursor = insertion
    route.insertion_dwell_complete = True
    route.plug_insertion_last_finite_pose = endpoint.copy()
    invalid = np.full(7, np.nan, dtype=np.float32)

    action, index = route.target(invalid, 1.0, lookahead=4)

    assert index == insertion
    assert np.all(np.isfinite(action))
    assert action[7] == 0.0
    assert float(np.linalg.norm(action[:3] - endpoint[:3])) >= 0.0014
    assert route.plug_insertion_search_phase == "regrasp"


def test_plug_insertion_search_is_limited_to_ten_candidates():
    assert len(RLBenchTrajectoryRoute._plug_insertion_candidates()) == 10


def test_plug_insertion_search_is_opt_in(tmp_path):
    route = _blocked_plug_route(tmp_path, enabled=False)
    insertion = 29
    endpoint = route.selected.ee_pose[insertion].copy()
    blocked = endpoint.copy()
    blocked[1] -= 0.04
    for _ in range(12):
        route.target(blocked, 0.0, lookahead=4)
    assert route.plug_insertion_search_phase is None
    assert route.plug_insertion_search_index == -1

    route.cursor = insertion
    route.insertion_dwell_complete = True
    action, index = route.target(endpoint, 1.0, lookahead=4)
    assert index >= insertion
    assert action[7] == 1.0
    assert route.plug_insertion_search_phase is None


def test_umbrella_handle_axis_xy_uses_directed_rgbd_component():
    rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
    points = np.full((128, 128, 3), np.nan, dtype=np.float32)
    rgb[60:68, 50:54] = np.asarray([44, 31, 27], dtype=np.uint8)
    for y in range(60, 68):
        for x in range(50, 54):
            points[y, x] = np.asarray(
                [0.10 + 0.002 * (y - 60), 0.20 - 0.001 * (y - 60), 0.98],
                dtype=np.float32,
            )

    axis = umbrella_handle_axis_xy(rgb, points)

    assert axis is not None
    np.testing.assert_allclose(
        axis, np.asarray([2.0, -1.0], np.float32) / np.sqrt(5.0), atol=1e-5
    )


def test_umbrella_body_axis_xy_is_rotation_invariant():
    rgb = np.full((64, 64, 3), [170, 130, 60], dtype=np.uint8)
    points = np.full((64, 64, 3), np.nan, dtype=np.float32)
    component = []
    for index in range(12):
        y = 32 + index
        for x in range(20, 24):
            rgb[y, x] = np.asarray([62, 61, 60], dtype=np.uint8)
            points[y, x] = np.asarray(
                [0.05 + 0.003 * index, 0.20 + 0.004 * index, 0.96],
                dtype=np.float32,
            )
            component.append((y, x))

    axis = umbrella_body_axis_xy(rgb, points)

    assert axis is not None
    expected = np.asarray([3.0, 4.0], np.float32) / 5.0
    assert abs(float(axis @ expected)) >= 0.999


def test_umbrella_body_grasp_axis_points_opposite_projection_skew():
    rgb = np.full((64, 64, 3), [170, 130, 60], dtype=np.uint8)
    points = np.full((64, 64, 3), np.nan, dtype=np.float32)
    for index in range(12):
        width = 5 if index < 7 else 2
        for offset in range(width):
            y, x = 28 + index, 20 + offset
            rgb[y, x] = np.asarray([62, 61, 60], dtype=np.uint8)
            points[y, x] = np.asarray(
                [0.05 + 0.004 * index, 0.20 + 0.001 * offset, 0.96],
                dtype=np.float32,
            )

    geometry = umbrella_body_geometry(rgb, points)
    grasp_axis = umbrella_body_grasp_axis_xy(rgb, points)

    assert geometry is not None and grasp_axis is not None
    expected_sign = -1.0 if geometry[4] >= 0.0 else 1.0
    assert float(grasp_axis @ geometry[1]) * expected_sign >= 0.999


def test_umbrella_wrist_carry_measurement_excludes_gripper_and_stand():
    rgb = np.full((32, 32, 3), [170, 130, 60], dtype=np.uint8)
    points = np.full((32, 32, 3), np.nan, dtype=np.float32)
    reference = np.asarray([0.2, -0.1, 1.1], np.float32)
    carried = np.asarray([0.23, -0.08, 0.99], np.float32)
    rgb[10:13, 10:13] = 55
    points[10:13, 10:13] = carried
    rgb[5:8, 5:8] = 55
    points[5:8, 5:8] = reference + np.asarray([0.0, 0.0, -0.02], np.float32)
    rgb[20:23, 20:23] = 55
    points[20:23, 20:23] = reference + np.asarray([0.0, 0.0, -0.30], np.float32)

    measurement = umbrella_wrist_carry_measurement(rgb, points, reference)

    assert measurement is not None
    np.testing.assert_allclose(measurement, carried, atol=1e-7)


def test_put_grasp_yaw_alignment_decays_to_canonical_release(tmp_path):
    task = "put_umbrella_in_umbrella_stand"
    route = RLBenchTrajectoryRoute(
        tmp_path, (task,), put_grasp_yaw_alignment=True
    )
    poses = np.zeros((11, 7), dtype=np.float32)
    poses[:, 0] = np.linspace(0.0, 0.10, len(poses), dtype=np.float32)
    poses[:, 6] = 1.0
    gripper = np.asarray([1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1], np.float32)
    route.selected = SelectedTrajectory(
        path=tmp_path / "episode0.npz",
        retrieval_distance=0.0,
        ee_pose=poses,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=2,
        scene_yaw_delta=0.4,
    )
    route.selected_task = task

    assert route._scene_yaw_for_index(0) == pytest.approx(0.0)
    assert route._scene_yaw_for_index(2) == pytest.approx(0.4)
    assert 0.0 < route._scene_yaw_for_index(5) < 0.4
    assert route._scene_yaw_for_index(9) == pytest.approx(0.0)
    np.testing.assert_allclose(
        route._orientation_for_index(9), poses[9, 3:7], atol=1e-6
    )


def test_task_isolated_route_metric_changes_only_enabled_task(tmp_path):
    dimension = 2 * 16 * 16 * 3
    projection = np.zeros((2, dimension), dtype=np.float32)
    projection[0, 0] = 4.0
    projection[1, 1] = 0.1
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("metric_task", "fallback_task"),
        route_metric_task_projections={"metric_task": projection},
        route_metric_blend_alpha_by_task={"metric_task": 1.0},
    )
    features = np.zeros((2, dimension), dtype=np.float32)
    features[0, 0] = 1.0
    features[1, 1] = 1.0
    query = np.zeros(dimension, dtype=np.float32)
    query[0], query[1] = 1.0, 2.0
    query /= np.linalg.norm(query)

    assert np.argmin(route._blended_route_distances(
        "metric_task", query, features
    )) == 0
    assert np.argmin(route._blended_route_distances(
        "fallback_task", query, features
    )) == 1


def test_task_isolated_route_metric_requires_matching_alpha_tasks(tmp_path):
    dimension = 2 * 16 * 16 * 3
    with pytest.raises(ValueError, match="identical tasks"):
        RLBenchTrajectoryRoute(
            tmp_path,
            ("metric_task",),
            route_metric_task_projections={
                "metric_task": np.zeros((2, dimension), dtype=np.float32)
            },
            route_metric_blend_alpha_by_task={},
        )
