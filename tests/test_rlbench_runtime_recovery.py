from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from run_eiwam_rlbench import (
    completed_gripper_close_open,
    parse_task_checkpoint_specs,
    parse_task_keypose_config_specs,
    recover_finite_ee_pose,
    recover_finite_latent_action,
    stabilize_observation_progress_anchor,
    trajectory_episode_index,
)


def test_finite_ee_pose_passes_through() -> None:
    expected = np.asarray([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], np.float32)
    observed, recovered = recover_finite_ee_pose(expected, None)
    np.testing.assert_array_equal(observed, expected)
    assert recovered is False


def test_nonfinite_ee_pose_uses_previous_frame() -> None:
    previous = np.asarray([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], np.float32)
    invalid = previous.copy()
    invalid[2] = np.nan
    observed, recovered = recover_finite_ee_pose(invalid, previous)
    np.testing.assert_array_equal(observed, previous)
    assert recovered is True


def test_first_or_previous_invalid_pose_is_rejected() -> None:
    invalid = np.full(7, np.nan, np.float32)
    with pytest.raises(ValueError, match="first RLBench EE pose"):
        recover_finite_ee_pose(invalid, None)
    with pytest.raises(ValueError, match="previous RLBench EE pose"):
        recover_finite_ee_pose(invalid, invalid)


def test_nonfinite_latent_action_becomes_hold() -> None:
    invalid = np.asarray([np.nan, 1, 2, 3, 4, 5, 0], np.float32)
    observed, recovered = recover_finite_latent_action(invalid, gripper=1.0)
    np.testing.assert_array_equal(
        observed, np.asarray([0, 0, 0, 0, 0, 0, 1], np.float32)
    )
    assert recovered is True


def test_finite_latent_action_passes_through() -> None:
    expected = np.asarray([1, 2, 3, 4, 5, 6, 0], np.float32)
    observed, recovered = recover_finite_latent_action(expected, gripper=1.0)
    np.testing.assert_array_equal(observed, expected)
    assert recovered is False


def test_forward_only_observation_anchor_rejects_visual_rewind() -> None:
    assert stabilize_observation_progress_anchor(116, 106, True) == 116
    assert stabilize_observation_progress_anchor(116, 126, True) == 126
    assert stabilize_observation_progress_anchor(116, 106, False) == 106
    with pytest.raises(ValueError, match="non-negative"):
        stabilize_observation_progress_anchor(-1, 0, True)


def test_gripper_history_detects_only_completed_release() -> None:
    route = np.asarray([1, 1, 0, 0, 1, 1], np.float32)
    assert completed_gripper_close_open(route, 1, 1.0) is False
    assert completed_gripper_close_open(route, 3, 0.0) is False
    assert completed_gripper_close_open(route, 5, 1.0) is True
    with pytest.raises(ValueError, match="cursor"):
        completed_gripper_close_open(route, 6, 1.0)


def test_trajectory_episode_index_is_explicit() -> None:
    assert trajectory_episode_index("/tmp/episode20.npz") == 20
    with pytest.raises(ValueError, match="episode path"):
        trajectory_episode_index("/tmp/not_an_episode.npz")


def test_task_progress_checkpoint_specs_route_without_override() -> None:
    routed = parse_task_checkpoint_specs(
        ["slide_cabinet_open=/tmp/slide.pt", "toilet_seat_up=/tmp/toilet.pt"]
    )
    assert routed == {
        "slide_cabinet_open": Path("/tmp/slide.pt"),
        "toilet_seat_up": Path("/tmp/toilet.pt"),
    }
    with pytest.raises(ValueError, match="duplicate"):
        parse_task_checkpoint_specs(
            ["slide_cabinet_open=/a", "slide_cabinet_open=/b"]
        )
    with pytest.raises(ValueError, match="TASK=PATH"):
        parse_task_checkpoint_specs(["missing-separator"])


def test_task_keypose_configs_are_isolated_and_typed() -> None:
    routed = parse_task_keypose_config_specs([
        "plug_charger_in_power_supply=12,0.0081,77,4,20,3,1,1,0.15",
        "put_umbrella_in_umbrella_stand=2,1,16,8,400,1,1,1,0.15",
    ])
    assert routed["plug_charger_in_power_supply"] == {
        "window": 12,
        "threshold": 0.0081,
        "min_step": 77,
        "horizon": 4,
        "cooldown": 20,
        "max_triggers": 3,
        "limit_scale": 1.0,
        "action_scale": 1.0,
        "progress_max_advance": 0.15,
    }
    assert routed["put_umbrella_in_umbrella_stand"]["min_step"] == 16
    with pytest.raises(ValueError, match="duplicate"):
        parse_task_keypose_config_specs([
            "plug=12,0.008,77,4,20,3,1,1,0.15",
            "plug=2,1,16,8,400,1,1,1,0.15",
        ])
    with pytest.raises(ValueError, match="syntax"):
        parse_task_keypose_config_specs(["put=2,1,16"])
