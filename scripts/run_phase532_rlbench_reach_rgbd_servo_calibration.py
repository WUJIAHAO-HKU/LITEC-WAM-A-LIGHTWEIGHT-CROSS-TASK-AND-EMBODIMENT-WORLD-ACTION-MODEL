#!/usr/bin/env python3
"""Strict RGB-D observation-grounded reach calibration on episodes 72--75.

The target centroid is extracted from the ordinary front RGB image and aligned
point cloud already supplied to the policy.  No simulator state, validation
episode, or sealed-test observation is used.
"""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TASK = "reach_target"
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--position-only-tasks", TASK,
        "--reach-target-servo-weight", "1.0",
        "--reach-target-max-step", "0.04",
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase532-reach-rgbd-servo-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": False,
    "observation_grounded_rgbd_servo": True,
    "ordinary_observation_modalities": ["front_rgb", "front_point_cloud"],
    "simulator_privileged_state_used": False,
    "reach_target_servo_weight": 1.0,
    "reach_target_max_step_m": 0.04,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
