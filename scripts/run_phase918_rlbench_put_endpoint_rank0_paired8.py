#!/usr/bin/env python3
"""Paired gate for confidence-routed endpoint adaptation on PutUmbrella."""

from __future__ import annotations

import run_phase917_rlbench_put_endpoint_paired8 as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-rank0-only",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase918-put-endpoint-rank0-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase918_confidence_routed_endpoint_adapter": {
        "task": base.base.TASK,
        "baseline_successes": 2,
        "baseline_success_seeds": [730072, 730074],
        "screen_new_success_seed": 730077,
        "activation": "put_task_and_missing_handle_and_sparse_body_route_rank0",
        "adapter_parameter_count": 216,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.base.ENDPOINT_ADAPTER.exists():
        raise FileNotFoundError(base.base.ENDPOINT_ADAPTER)
    runner.main()
