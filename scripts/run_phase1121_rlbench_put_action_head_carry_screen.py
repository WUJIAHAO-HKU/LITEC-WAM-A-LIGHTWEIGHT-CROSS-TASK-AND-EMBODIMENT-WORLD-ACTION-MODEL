#!/usr/bin/env python3
"""Carry-observed selection screen for the PutUmbrella action head."""

from __future__ import annotations

import run_phase1120_rlbench_put_action_head_screen as base


runner = base.runner
runner.SEEDS = (730064,)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1121-put-action-head-carry-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1121_put_world_action_carry_screen": {
        "screen_seed": 730064,
        "baseline_carry_tip_memory": "accepted",
        "screen_split": "offline_selection_64_71",
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
