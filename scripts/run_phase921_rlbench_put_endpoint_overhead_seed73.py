#!/usr/bin/env python3
"""Screen collision-safe overhead approach for a large Put endpoint correction."""

from __future__ import annotations

import run_phase919_rlbench_strict_composite_v29_endpoint_rank0 as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-overhead-approach",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase921-put-overhead-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase921_observation_conditioned_overhead_screen": {
        "task": TASK,
        "seed": 730073,
        "baseline_success": False,
        "activation": "endpoint_correction_greater_than_0.08m",
        "overhead_clearance_m": 0.12,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
