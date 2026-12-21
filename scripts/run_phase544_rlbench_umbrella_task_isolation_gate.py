#!/usr/bin/env python3
"""Strict development gate for task-isolated umbrella routing.

Both umbrella tasks retain train-only episodic routing, while the RGB-D grasp
alignment selected for TakeUmbrella is explicitly prevented from changing
PutUmbrella.  The shared EI-WAM adapter remains frozen and episodes 80+ are not
accessed.
"""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TAKE_TASK = "take_umbrella_out_of_umbrella_stand"
PUT_TASK = "put_umbrella_in_umbrella_stand"
TASKS = (TAKE_TASK, PUT_TASK)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", *TASKS,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-umbrella-grasp-alignment",
        "--trajectory-route-umbrella-grasp-alignment-tasks", TAKE_TASK,
    ]
    return command


runner.TASKS = TASKS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase544-umbrella-task-isolation-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_tasks": list(TASKS),
    "rgbd_grasp_alignment_tasks": [TAKE_TASK],
    "rgbd_grasp_alignment_excluded_tasks": [PUT_TASK],
    "closed_loop_development_episode_indices": [72, 79],
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
