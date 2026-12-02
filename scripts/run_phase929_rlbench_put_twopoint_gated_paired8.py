#!/usr/bin/env python3
"""Eight-seed gate for flip-conditioned wrist two-point registration."""

from __future__ import annotations

import run_phase928_rlbench_put_twopoint_paired8 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase929-put-twopoint-gated-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase929_flip_conditioned_two_point_gate": {
        "task": "put_umbrella_in_umbrella_stand",
        "baseline_successes": 3,
        "baseline_success_seeds": [730072, 730074, 730077],
        "screen_new_success_seed": 730073,
        "activation": "large_endpoint_correction_and_opposite_endpoint_flip",
        "ordinary_routes_unchanged": True,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
