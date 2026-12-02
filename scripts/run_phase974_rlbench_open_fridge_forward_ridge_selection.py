#!/usr/bin/env python3
"""Full selection gate for monotonic progress plus gated RGB-D alignment."""

from __future__ import annotations

import run_phase973_rlbench_open_fridge_forward_ridge_core2 as core


core.runner.SEEDS = tuple(range(730064, 730072))
core.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase974-open-fridge-forward-ridge-selection.v1"
)
core.runner.POLICY_METADATA_EXTRA = {
    **core.runner.POLICY_METADATA_EXTRA,
    "phase974_forward_ridge_selection": {
        "state_bank": str(core.base.base.STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "visual_progress_is_monotonic": True,
        "ridge_maximum_xy_shift_m": 0.05,
        "ridge_minimum_retrieval_distance": 0.045,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    core.runner.main()
