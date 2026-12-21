#!/usr/bin/env python3
"""Held-out development gate for selected OpenFridge receding rebase."""

from __future__ import annotations

import run_phase863_rlbench_open_fridge_selection_receding_rebase as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase865-open-fridge-dev-receding-rebase.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase865_open_fridge_receding_rebase_heldout_development": {
        "selection_decision": (
            "results/phase864_rlbench_open_fridge_receding_rebase_decision/decision.json"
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
