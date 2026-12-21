#!/usr/bin/env python3
"""Matched-concurrency baseline for the Phase 873 OpenFridge selection gate."""

from __future__ import annotations

import run_phase829_rlbench_strict_composite_v26_taskisolated as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase874-open-fridge-paired-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase874_matched_selection_baseline": {
        "task": "open_fridge",
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "parallelism": 4,
        "candidate_phase": 873,
        "learned_contact_recovery_enabled": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
