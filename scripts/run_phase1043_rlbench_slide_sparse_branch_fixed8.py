#!/usr/bin/env python3
"""Final eight-state Slide gate for forced-branch-only RGB-D recovery."""

from __future__ import annotations

import run_phase1038_rlbench_slide_gated_se2_fixed8 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1043-slide-sparse-branch-fixed8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1043_slide_sparse_branch_fixed8": {
        "paired_fixed_state_baseline_successes": 7,
        "paired_fixed_state_trials": 8,
        "enhancements_require_forced_route_branch": True,
        "expected_new_success_seeds": [730079],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
