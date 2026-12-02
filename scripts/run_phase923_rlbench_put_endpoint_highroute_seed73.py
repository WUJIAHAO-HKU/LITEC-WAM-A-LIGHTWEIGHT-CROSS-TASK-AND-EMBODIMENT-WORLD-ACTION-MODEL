#!/usr/bin/env python3
"""Screen a high translated demonstration entry for Put endpoint correction."""

from __future__ import annotations

import run_phase922_rlbench_put_endpoint_side_seed73 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase923-put-highroute-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase923_high_translated_route_entry": {
        "task": base.base.TASK,
        "seed": 730073,
        "baseline_success": False,
        "pregrasp_reference_steps": 29,
        "minimum_entry_height_m": 1.06,
        "local_approach_transform": "full_observed_endpoint_translation",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
