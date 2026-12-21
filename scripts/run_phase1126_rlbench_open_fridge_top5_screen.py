#!/usr/bin/env python3
"""One-seed selection screen for OpenFridge top-5 sparse-route recovery."""

from __future__ import annotations

import run_phase1124_rlbench_open_fridge_selection_baseline as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-tasks",
        "close_microwave",
        "open_box",
        "open_fridge",
        "--trajectory-route-alternate-max-candidates",
        "5",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1126-open-fridge-top5-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1126_open_fridge_top5_screen": {
        "screen_seed": 730064,
        "screen_split": "offline_selection_64_71",
        "maximum_train_route_candidates": 5,
        "activation": "open_fridge_observation_progress_stall",
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
