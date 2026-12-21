#!/usr/bin/env python3
"""Full MT15 regression with confidence-routed Put endpoint adaptation."""

from __future__ import annotations

from pathlib import Path

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
parent_policy_command = base.policy_command
ENDPOINT_ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase802_rlbench_put_endpoint_adapter/put_endpoint_adapter.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-adapter",
        str(ENDPOINT_ADAPTER),
        "--trajectory-route-put-endpoint-rank0-only",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase919-strict-composite-v29-endpoint-rank0.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_put_confidence_routed_endpoint_v29": {
        "task": "put_umbrella_in_umbrella_stand",
        "artifact": str(ENDPOINT_ADAPTER),
        "adapter_parameter_count": 216,
        "paired_fixed_state_baseline_successes": 2,
        "paired_fixed_state_candidate_successes": 3,
        "paired_fixed_state_trials": 8,
        "new_success_seeds": [730077],
        "lost_success_seeds": [],
        "activation": "missing_handle_and_sparse_body_route_rank0",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not ENDPOINT_ADAPTER.exists():
        raise FileNotFoundError(ENDPOINT_ADAPTER)
    runner.main()
