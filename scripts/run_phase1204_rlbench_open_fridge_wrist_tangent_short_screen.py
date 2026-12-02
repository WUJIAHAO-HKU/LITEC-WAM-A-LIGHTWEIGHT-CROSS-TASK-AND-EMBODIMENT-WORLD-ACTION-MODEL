#!/usr/bin/env python3
"""One-seed screen for a short wrist-RGB-D OpenFridge tangent pulse."""

from __future__ import annotations

import run_phase981_rlbench_open_fridge_arc10mm_gate as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-visual-tangent-recovery",
        "--trajectory-route-open-fridge-visual-tangent-step", "0.002",
        "--trajectory-route-open-fridge-visual-tangent-steps", "8",
        "--trajectory-route-open-fridge-visual-tangent-min-progress", "0.50",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1204-open-fridge-wrist-tangent-short-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1204_open_fridge_wrist_tangent_short_screen": {
        "screen_seed": 730073,
        "rgbd_view": "wrist",
        "per_step_m": 0.002,
        "steps": 8,
        "maximum_cumulative_command_m": 0.016,
        "maximum_train_episode_index": 63,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
