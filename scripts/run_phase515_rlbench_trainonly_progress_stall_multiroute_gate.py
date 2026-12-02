#!/usr/bin/env python3
"""Weak-task gate for learned progress-stall multi-route recovery."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
PROGRESS_CHECKPOINT = (
    runner.ROOT
    / "results/phase512_rlbench_trainonly_weak5_observation_progress"
    / "seed_20260910/route_best.pt"
)
WEAK_TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_microwave",
    "open_fridge",
)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", *WEAK_TASKS,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint",
        str(PROGRESS_CHECKPOINT),
        "--trajectory-route-observation-progress-stall-recovery",
        "--trajectory-route-observation-progress-stall-window", "32",
        "--trajectory-route-observation-progress-stall-min-step", "40",
        "--trajectory-route-observation-progress-stall-min-delta", "0.02",
    ]
    return command


runner.TASKS = WEAK_TASKS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase515-trainonly-progress-stall-multiroute-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "learned_progress_stall_multiroute_v1",
    "trajectory_route_tasks": list(WEAK_TASKS),
    "maximum_route_candidates": 3,
    "observation_progress_enabled": True,
    "observation_progress_cursor_anchor_enabled": False,
    "observation_progress_stall_recovery_enabled": True,
    "observation_progress_stall_window": 32,
    "observation_progress_stall_min_step": 40,
    "observation_progress_stall_min_delta": 0.02,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
