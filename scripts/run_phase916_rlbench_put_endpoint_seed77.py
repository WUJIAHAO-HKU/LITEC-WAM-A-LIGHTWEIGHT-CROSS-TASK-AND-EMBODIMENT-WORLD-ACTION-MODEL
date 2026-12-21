#!/usr/bin/env python3
"""Recheck the train-only endpoint adapter on its prior winning Put seed."""

from __future__ import annotations

import run_phase915_rlbench_put_endpoint_seed73 as base


runner = base.runner
runner.SEEDS = (730077,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase916-put-endpoint-seed77.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase916_current_stack_endpoint_recheck": {
        "task": base.TASK,
        "seed": 730077,
        "prior_endpoint_stack_success": True,
        "current_phase913_baseline_success": False,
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
