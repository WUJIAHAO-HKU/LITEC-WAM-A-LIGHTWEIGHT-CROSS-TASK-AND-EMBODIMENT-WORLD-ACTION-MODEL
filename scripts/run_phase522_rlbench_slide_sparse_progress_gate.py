#!/usr/bin/env python3
"""Held-out slide gate for task-sparse observation-progress routing."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
PROGRESS_CHECKPOINT = (
    runner.ROOT
    / "results/phase512_rlbench_trainonly_weak5_observation_progress"
    / "seed_20260910/route_best.pt"
)
TASK = "slide_cabinet_open"
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", TASK,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-observation-progress-checkpoint",
        str(PROGRESS_CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-anchor",
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730076, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase522-slide-sparse-progress-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "task_sparse_progress_anchor_v1",
    "trajectory_route_tasks": [TASK],
    "observation_progress_tasks": [TASK],
    "observation_progress_train_episode_indices": [0, 63],
    "observation_progress_selection_episode_indices": [64, 71],
    "heldout_development_gate_seeds": list(range(730076, 730080)),
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
