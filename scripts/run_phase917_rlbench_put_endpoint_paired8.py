#!/usr/bin/env python3
"""Paired eight-seed gate for the endpoint adapter on the Phase913 stack."""

from __future__ import annotations

import run_phase915_rlbench_put_endpoint_seed73 as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase917-put-endpoint-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase917_current_stack_endpoint_paired_gate": {
        "task": base.TASK,
        "baseline_successes": 2,
        "baseline_success_seeds": [730072, 730074],
        "screen_new_success_seed": 730077,
        "adapter_parameter_count": 216,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.ENDPOINT_ADAPTER.exists():
        raise FileNotFoundError(base.ENDPOINT_ADAPTER)
    runner.main()
