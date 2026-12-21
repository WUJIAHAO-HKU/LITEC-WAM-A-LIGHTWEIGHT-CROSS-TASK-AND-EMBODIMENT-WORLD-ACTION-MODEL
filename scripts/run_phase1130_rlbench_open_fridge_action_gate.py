#!/usr/bin/env python3
"""Closed-loop gate for the selected OpenFridge world-action correction."""

from __future__ import annotations

import run_phase1129_rlbench_open_fridge_action_paired8 as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1130-open-fridge-action-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1130_open_fridge_closed_loop_gate": {
        "selection_baseline_successes": 1,
        "selection_candidate_successes": 3,
        "selection_trials": 8,
        "selection_new_success_seeds": [730064, 730067],
        "selection_lost_success_seeds": [],
        "closed_loop_gate_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
