#!/usr/bin/env python3
"""Paired eight-seed selection test for OpenFridge world-action correction."""

from __future__ import annotations

import run_phase1128_rlbench_open_fridge_direct_action_screen as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1129-open-fridge-action-paired8.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1129_open_fridge_paired_selection": {
        "baseline_successes": 1,
        "baseline_trials": 8,
        "screen_new_success_seed": 730064,
        "candidate_trials": 8,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
