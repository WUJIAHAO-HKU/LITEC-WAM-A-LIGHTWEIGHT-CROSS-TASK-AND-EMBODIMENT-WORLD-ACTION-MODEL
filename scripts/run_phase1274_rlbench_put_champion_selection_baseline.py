#!/usr/bin/env python3
"""Current PutUmbrella champion on the untouched selection-state bank."""

from __future__ import annotations

import run_phase918_rlbench_put_endpoint_rank0_paired8 as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1274-put-champion-selection-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1274_put_champion_selection_baseline": {
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
