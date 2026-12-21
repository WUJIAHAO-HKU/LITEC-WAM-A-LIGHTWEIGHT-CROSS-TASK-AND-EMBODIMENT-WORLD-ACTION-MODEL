#!/usr/bin/env python3
"""Strict selection split baseline for the accepted OpenFridge policy."""

from __future__ import annotations

import run_phase1118_rlbench_put_selection_baseline as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1124-open-fridge-selection-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1124_open_fridge_selection_baseline": {
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "official_validation_episode_indices": [80, 89],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
