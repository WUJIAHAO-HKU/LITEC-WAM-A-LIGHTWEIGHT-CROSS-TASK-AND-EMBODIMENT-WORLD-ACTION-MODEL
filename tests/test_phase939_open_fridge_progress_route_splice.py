from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from sparseroute_wam.models.rlbench_trajectory_route import (
        RLBenchTrajectoryRoute,
        SelectedTrajectory,
        open_fridge_tangent_direction,
    )
except ModuleNotFoundError:
    from rlbench_trajectory_route import (
        RLBenchTrajectoryRoute,
        SelectedTrajectory,
        open_fridge_tangent_direction,
    )


def _trajectory(length: int, x_offset: float) -> tuple[np.ndarray, np.ndarray]:
    pose = np.zeros((length, 7), dtype=np.float32)
    pose[:, 0] = x_offset + np.linspace(0.0, 0.2, length)
    pose[:, 2] = 1.0
    pose[:, 6] = 1.0
    gripper = np.ones(length, dtype=np.float32)
    gripper[4:] = 0.0
    return pose, gripper


def test_progress_route_splice_preserves_live_pose_and_closed_suffix(tmp_path: Path) -> None:
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_progress_route_splice=True,
    )
    first_pose, first_gripper = _trajectory(20, 0.0)
    second_pose, second_gripper = _trajectory(20, 0.05)
    first_path = tmp_path / "episode0.npz"
    second_path = tmp_path / "episode1.npz"
    np.savez(first_path, ee_pose=first_pose, gripper=first_gripper)
    np.savez(second_path, ee_pose=second_pose, gripper=second_gripper)
    route.selected_task = "open_fridge"
    route.selected = SelectedTrajectory(
        path=first_path,
        retrieval_distance=0.1,
        ee_pose=first_pose,
        gripper=first_gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=4,
    )
    route.alternate_paths = [first_path, second_path]
    route.alternate_distances = [0.1, 0.2]
    live_pose = second_pose[12].copy()
    live_pose[1] = -0.03
    live_pose[3:7] = np.asarray(
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32
    )

    assert route.activate_open_fridge_progress_route_splice(
        live_pose, observed_progress=12 / 19, current_gripper=0.0
    )
    assert route.alternate_index == 1
    assert route.cursor == 12
    np.testing.assert_allclose(
        route.selected.ee_pose[route.cursor, :3] + route._offset_for_index(route.cursor),
        live_pose[:3],
        atol=1e-6,
    )
    assert route.selected.gripper[route.cursor] == 0.0
    assert route.grasp_dwell_complete
    np.testing.assert_allclose(
        route._orientation_for_index(route.cursor), live_pose[3:7], atol=1e-6
    )
    next_position = (
        route.selected.ee_pose[route.cursor + 1, :3]
        + route._offset_for_index(route.cursor + 1)
    )
    demonstrated_step = second_pose[13, :3] - second_pose[12, :3]
    expected_step = demonstrated_step
    np.testing.assert_allclose(next_position - live_pose[:3], expected_step, atol=1e-6)

    assert route.restart_open_fridge_spliced_route_for_contact_loss()
    assert route.alternate_index == 1
    assert route.cursor == 0
    assert route.selected.orientation_offset_xyzw is None
    np.testing.assert_allclose(route.selected.translation_offset, 0.0)
    np.testing.assert_allclose(route.selected.final_translation_offset, 0.0)
    assert not route.grasp_dwell_complete
    assert route.alternate_reset_active


def test_progress_route_splice_rejects_open_gripper(tmp_path: Path) -> None:
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_progress_route_splice=True,
    )
    pose, gripper = _trajectory(20, 0.0)
    first_path = tmp_path / "episode0.npz"
    second_path = tmp_path / "episode1.npz"
    np.savez(first_path, ee_pose=pose, gripper=gripper)
    np.savez(second_path, ee_pose=pose, gripper=gripper)
    route.selected_task = "open_fridge"
    route.selected = SelectedTrajectory(
        path=first_path,
        retrieval_distance=0.1,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=4,
    )
    route.alternate_paths = [first_path, second_path]
    route.alternate_distances = [0.1, 0.2]
    assert not route.activate_open_fridge_progress_route_splice(
        pose[12], observed_progress=12 / 19, current_gripper=1.0
    )
    assert route.alternate_index == 0


def test_open_fridge_tangent_follows_demonstrated_opening_direction() -> None:
    positive = open_fridge_tangent_direction(
        np.asarray([1.0, 0.0]), np.asarray([0.0, 0.2])
    )
    negative = open_fridge_tangent_direction(
        np.asarray([1.0, 0.0]), np.asarray([0.0, -0.2])
    )
    np.testing.assert_allclose(positive, [0.0, 1.0])
    np.testing.assert_allclose(negative, [0.0, -1.0])
    assert open_fridge_tangent_direction(np.zeros(2), np.ones(2)) is None


def test_progress_route_splice_keeps_train_arc_extension(tmp_path: Path) -> None:
    route = RLBenchTrajectoryRoute(
        tmp_path,
        ("open_fridge",),
        open_fridge_progress_route_splice=True,
        open_fridge_arc_extension_m=0.05,
    )
    length = 24
    angle = np.linspace(0.0, 0.65, length, dtype=np.float32)
    pose = np.zeros((length, 7), dtype=np.float32)
    pose[:, 0] = 0.30 * np.cos(angle)
    pose[:, 1] = 0.30 * np.sin(angle)
    pose[:, 2] = 1.0
    pose[:, 6] = 1.0
    gripper = np.ones(length, dtype=np.float32)
    gripper[4:] = 0.0
    first_path = tmp_path / "episode0.npz"
    second_path = tmp_path / "episode1.npz"
    np.savez(first_path, ee_pose=pose, gripper=gripper)
    np.savez(second_path, ee_pose=pose, gripper=gripper)
    route.selected_task = "open_fridge"
    route.selected = SelectedTrajectory(
        path=first_path,
        retrieval_distance=0.1,
        ee_pose=pose,
        gripper=gripper,
        translation_offset=np.zeros(3, dtype=np.float32),
        final_translation_offset=np.zeros(3, dtype=np.float32),
        alignment_index=4,
    )
    route.alternate_paths = [first_path, second_path]
    route.alternate_distances = [0.1, 0.2]

    assert route.activate_open_fridge_progress_route_splice(
        pose[15], observed_progress=15 / (length - 1), current_gripper=0.0
    )
    assert route.selected.terminal_arc_delta is not None
    assert np.isclose(np.linalg.norm(route.selected.terminal_arc_delta[:2]), 0.05, atol=2e-3)
    assert route.selected.terminal_arc_yaw == 0.0

    assert route.restart_open_fridge_spliced_route_for_contact_loss()
    assert route.selected.terminal_arc_delta is not None
    assert np.isclose(np.linalg.norm(route.selected.terminal_arc_delta[:2]), 0.05, atol=2e-3)
    assert route.selected.terminal_arc_yaw == 0.0
