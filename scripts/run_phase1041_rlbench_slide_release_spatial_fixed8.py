#!/usr/bin/env python3
"""Eight-state Slide gate for the accepted non-stalling SE(2) recovery."""

from __future__ import annotations

import run_phase1038_rlbench_slide_gated_se2_fixed8 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1041-slide-release-spatial-fixed8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1041_slide_release_spatial_fixed8": {
        "paired_fixed_state_baseline_successes": 7,
        "paired_fixed_state_trials": 8,
        "candidate_release_latch": "gripper_only_route_spatial_target_preserved",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
