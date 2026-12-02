#!/usr/bin/env python3
"""Selection baseline from the accepted OpenFridge champion branch."""

from __future__ import annotations

import run_phase980_rlbench_open_fridge_arc10mm_selection as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1131-open-fridge-champion-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1131_open_fridge_champion_selection": {
        "parent_gate": "phase1084/phase981",
        "parent_gate_successes": 5,
        "parent_gate_trials": 8,
        "offline_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
