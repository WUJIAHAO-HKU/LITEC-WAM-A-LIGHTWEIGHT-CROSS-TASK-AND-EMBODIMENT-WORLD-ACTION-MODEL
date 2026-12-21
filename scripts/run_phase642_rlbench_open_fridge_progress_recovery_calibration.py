#!/usr/bin/env python3
"""Calibration gate for learned OpenFridge progress-stall recovery."""

from __future__ import annotations

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "open_fridge"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase641_rlbench_open_fridge_observation_progress/selected/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint", str(CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "75",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase642-open-fridge-progress-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_fridge_observation_progress_recovery": {
        "checkpoint": str(CHECKPOINT),
        "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 75,
        "cursor_stall_window": 28,
        "incomplete_progress_threshold": 0.98,
        "threshold_source": "optimization_episodes_0_63_length_statistics",
        "optimization_median_trajectory_steps": 186.5,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
