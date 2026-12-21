#!/usr/bin/env python3
"""Eight-seed paired gate for opposite-end two-point Put registration."""

from __future__ import annotations

import run_phase927_rlbench_put_endpoint_twopoint_seed73 as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase928-put-twopoint-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase928_wrist_rgbd_two_point_paired_gate": {
        "task": "put_umbrella_in_umbrella_stand",
        "baseline_successes": 3,
        "baseline_success_seeds": [730072, 730074, 730077],
        "screen_new_success_seed": 730073,
        "features": ["near_endpoint", "distal_endpoint"],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
