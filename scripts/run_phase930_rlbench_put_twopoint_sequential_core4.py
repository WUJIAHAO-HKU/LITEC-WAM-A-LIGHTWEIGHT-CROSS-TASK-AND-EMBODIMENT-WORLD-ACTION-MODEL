#!/usr/bin/env python3
"""Sequential core paired gate for flip-conditioned two-point registration."""

from __future__ import annotations

import run_phase929_rlbench_put_twopoint_gated_paired8 as base


runner = base.runner
runner.SEEDS = (730072, 730073, 730074, 730077)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase930-put-twopoint-sequential-core4.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase930_sequential_core_paired_gate": {
        "task": "put_umbrella_in_umbrella_stand",
        "preservation_seeds": [730072, 730074, 730077],
        "new_screen_seed": 730073,
        "expected_successes": 4,
        "trials": 4,
        "simulator_concurrency": 1,
        "reason": "remove measured multi-simulator physics variance",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
