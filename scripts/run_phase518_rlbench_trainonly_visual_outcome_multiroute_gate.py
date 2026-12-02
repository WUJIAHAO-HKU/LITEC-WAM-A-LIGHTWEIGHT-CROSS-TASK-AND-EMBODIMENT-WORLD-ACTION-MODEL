#!/usr/bin/env python3
"""Weak-task gate for visual-outcome-conditioned train-only route recovery."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
OUTCOME_CHECKPOINT = (
    runner.ROOT
    / "results/phase517_rlbench_trainonly_visual_outcome"
    / "seed_20260911/outcome_best.pt"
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
        "--trajectory-route-visual-outcome-checkpoint",
        str(OUTCOME_CHECKPOINT),
        "--trajectory-route-visual-outcome-recovery",
        "--trajectory-route-visual-outcome-threshold", "0.5",
        "--trajectory-route-visual-outcome-terminal-dwell", "8",
        "--trajectory-route-visual-outcome-confirmations", "2",
    ]
    return command


runner.TASKS = WEAK_TASKS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase518-trainonly-visual-outcome-multiroute-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "visual_outcome_multiroute_v1",
    "trajectory_route_tasks": list(WEAK_TASKS),
    "maximum_route_candidates": 3,
    "visual_outcome_enabled": True,
    "visual_outcome_train_episode_indices": [0, 63],
    "visual_outcome_selection_episode_indices": [64, 71],
    "visual_outcome_threshold": 0.5,
    "visual_outcome_terminal_dwell": 8,
    "visual_outcome_confirmations": 2,
    "observation_progress_enabled": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
