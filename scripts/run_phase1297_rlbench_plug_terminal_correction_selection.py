#!/usr/bin/env python3
"""Eight-seed paired selection gate for learned Plug terminal correction."""

from __future__ import annotations

import run_phase1295_rlbench_plug_terminal_correction_seed66 as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1297-plug-terminal-correction-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1297_paired_selection_gate": {
        "episode_indices": [64, 71],
        "baseline_phase1262_successes": 2,
        "baseline_phase1262_trials": 8,
        "baseline_success_seeds": [730065, 730066],
        "regression_gate_preserved_success_seeds": [730065, 730066],
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
