#!/usr/bin/env python3
"""Held-out development gate for selected OpenFridge top-5 recovery."""

from __future__ import annotations

import run_phase856_rlbench_open_fridge_selection_top5 as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase857-open-fridge-dev-top5.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase857_open_fridge_top5_heldout_development": {
        "selection_decision": (
            "results/phase856_rlbench_open_fridge_top5_pair/decision.json"
        ),
        "episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "selection_episode_indices": [64, 71],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
