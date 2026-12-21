#!/usr/bin/env python3
"""Paired Put selection gate for the body-missing confidence fallback."""

from __future__ import annotations

import run_phase1276_rlbench_put_body_missing_fallback_seed64 as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1277-put-body-missing-fallback-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1277_put_body_missing_confidence_fallback_selection": {
        "offline_selection_episode_indices": [64, 71],
        "screen_success_seed": 730064,
        "screen_success_steps": 41,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
