#!/usr/bin/env python3
"""Collect policy-visible terminal hard negatives on fixed dev-calibration seeds."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
OUTCOME_CHECKPOINT = (
    runner.ROOT
    / "results/phase517_rlbench_trainonly_visual_outcome"
    / "seed_20260911/outcome_best.pt"
)
CAPTURE_ROOT = (
    runner.ROOT
    / "results/phase519_rlbench_visual_outcome_hard_negatives/terminal_features"
)
WEAK_TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_microwave",
    "open_fridge",
)
CALIBRATION_SEEDS = tuple(range(730072, 730076))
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
        "--trajectory-route-visual-outcome-checkpoint",
        str(OUTCOME_CHECKPOINT),
        "--trajectory-route-visual-outcome-terminal-dwell", "8",
        "--trajectory-route-terminal-feature-capture-dir", str(CAPTURE_ROOT),
        "--trajectory-route-terminal-feature-capture-stride", "8",
    ]
    return command


runner.TASKS = WEAK_TASKS
runner.SEEDS = CALIBRATION_SEEDS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase519-visual-outcome-hard-negative-collection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "single_route_hard_negative_capture_v1",
    "trajectory_route_tasks": list(WEAK_TASKS),
    "visual_outcome_recovery_enabled": False,
    "hard_negative_capture_enabled": True,
    "hard_negative_calibration_seeds": list(CALIBRATION_SEEDS),
    "heldout_development_gate_seeds": list(range(730076, 730080)),
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
