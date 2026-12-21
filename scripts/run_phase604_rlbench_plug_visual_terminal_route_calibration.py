#!/usr/bin/env python3
"""Calibration gate for Plug: insertion search plus visual terminal-stall reroute."""

from __future__ import annotations

import run_phase549_rlbench_plug_insertion_search_calibration as base


runner = base.runner
parent_policy_command = runner.policy_command
PROGRESS_CHECKPOINT = (
    runner.ROOT
    / "results/phase512_rlbench_trainonly_weak5_observation_progress"
    / "seed_20260910/route_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint",
        str(PROGRESS_CHECKPOINT),
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-window", "24",
        "--trajectory-route-observation-progress-stall-min-step", "64",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase604-plug-visual-terminal-route-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "trajectory_route_configuration": (
        "plug_insertion_search_plus_visual_terminal_stall_reroute_v1"
    ),
    "maximum_route_candidates": 3,
    "observation_progress_cursor_anchor_enabled": False,
    "cursor_stall_recovery_enabled": True,
    "cursor_stall_window": 24,
    "cursor_stall_min_step": 64,
    "observation_progress_incomplete_threshold": 0.98,
    "selection_rule": "candidate_calibration_successes_strictly_greater_than_1_of_4",
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
