#!/usr/bin/env python3
"""Held-out dev gate for hard-negative-calibrated visual outcome recovery."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
OUTCOME_CHECKPOINT = (
    runner.ROOT
    / "results/phase520b_rlbench_calibrated_visual_outcome"
    / "seed_20260916/outcome_best.pt"
)
WEAK_TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_microwave",
    "open_fridge",
)
HELDOUT_DEVELOPMENT_SEEDS = tuple(range(730076, 730080))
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
        "--trajectory-route-visual-outcome-use-checkpoint-thresholds",
        "--trajectory-route-visual-outcome-terminal-dwell", "8",
        "--trajectory-route-visual-outcome-confirmations", "2",
        "--trajectory-route-visual-outcome-replay-current-if-no-alternate",
        "--trajectory-route-visual-outcome-max-current-replays", "2",
    ]
    return command


runner.TASKS = WEAK_TASKS
runner.SEEDS = HELDOUT_DEVELOPMENT_SEEDS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase521-heldout-visual-outcome-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "calibrated_visual_outcome_multiroute_v1",
    "trajectory_route_tasks": list(WEAK_TASKS),
    "maximum_route_candidates": 3,
    "visual_outcome_enabled": True,
    "visual_outcome_demo_train_episode_indices": [0, 63],
    "visual_outcome_demo_selection_episode_indices": [64, 71],
    "visual_outcome_hard_negative_train_seeds": [730072, 730073, 730074],
    "visual_outcome_hard_negative_selection_seeds": [730075],
    "heldout_development_gate_seeds": list(HELDOUT_DEVELOPMENT_SEEDS),
    "per_task_calibrated_thresholds_enabled": True,
    "visual_outcome_terminal_dwell": 8,
    "visual_outcome_confirmations": 2,
    "visual_outcome_replay_current_if_no_alternate": True,
    "visual_outcome_max_current_replays": 2,
    "observation_progress_enabled": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
