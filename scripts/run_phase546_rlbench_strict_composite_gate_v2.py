#!/usr/bin/env python3
"""Strict MT15 composite gate with four independently confirmed EI-WAM routes.

This combines only changes that passed calibration and held-out development
gates: RGB-D reach servo, task-isolated TakeUmbrella grasp alignment, slide
observation progress, and OpenMicrowave local RGB-D alignment.  PutUmbrella
retains its unaligned train-only route.  The shared adapter is frozen and no
episode 80+ is accessed.
"""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
PROGRESS_CHECKPOINT = (
    runner.ROOT
    / "results/phase512_rlbench_trainonly_weak5_observation_progress"
    / "seed_20260910/route_best.pt"
)
REACH_TASK = "reach_target"
TAKE_TASK = "take_umbrella_out_of_umbrella_stand"
PUT_TASK = "put_umbrella_in_umbrella_stand"
SLIDE_TASK = "slide_cabinet_open"
OPEN_MICROWAVE_TASK = "open_microwave"
ROUTED_TASKS = tuple(task for task in runner.TASKS if task != REACH_TASK)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--position-only-tasks", REACH_TASK,
        "--reach-target-servo-weight", "1.0",
        "--reach-target-max-step", "0.04",
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", *ROUTED_TASKS,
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
        "--trajectory-route-open-microwave-alignment",
        "--trajectory-route-observation-progress-checkpoint",
        str(PROGRESS_CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", SLIDE_TASK,
        "--trajectory-route-observation-progress-anchor",
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase546-strict-composite-v2.v1"
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_tasks": list(ROUTED_TASKS),
    "rgbd_reach_servo_tasks": [REACH_TASK],
    "rgbd_grasp_alignment_tasks": [TAKE_TASK],
    "rgbd_grasp_alignment_excluded_tasks": [PUT_TASK],
    "rgbd_local_handle_alignment_tasks": [OPEN_MICROWAVE_TASK],
    "observation_progress_tasks": [SLIDE_TASK],
    "observation_progress_train_episode_indices": [0, 63],
    "observation_progress_selection_episode_indices": [64, 71],
    "closed_loop_development_episode_indices": [72, 79],
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
