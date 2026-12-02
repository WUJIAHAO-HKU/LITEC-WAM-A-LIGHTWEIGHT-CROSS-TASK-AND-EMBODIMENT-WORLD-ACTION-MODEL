#!/usr/bin/env python3
"""Screen translated demonstration-side approach for large Put corrections."""

from __future__ import annotations

import run_phase921_rlbench_put_endpoint_overhead_seed73 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase922-put-side-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase922_translated_demonstration_side_approach": {
        "task": base.TASK,
        "seed": 730073,
        "baseline_success": False,
        "pregrasp_reference_steps": 14,
        "overhead_clearance_m": 0.12,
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
