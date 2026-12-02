#!/usr/bin/env python3
"""Paired PutUmbrella gate for the 216-parameter endpoint adapter."""

from __future__ import annotations

from pathlib import Path

import run_phase794_rlbench_put_statebank_body_attachment as body


runner = body.runner
parent_policy_command = body.policy_command
ENDPOINT_ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase802_rlbench_put_endpoint_adapter/put_endpoint_adapter.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-adapter",
        str(ENDPOINT_ADAPTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase803-put-statebank-endpoint.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase803_rotation_equivariant_endpoint_adapter": {
        "state_bank": str(body.yaw_retry.retry.sparse.STATE_BANK),
        "artifact": str(ENDPOINT_ADAPTER),
        "adapter_parameter_count": 216,
        "activation": "ordinary_handle_detector_missing",
        "optimization_episode_indices": [0, 63],
        "selection_episode_indices": [64, 71],
        "development_episode_indices": [72, 79],
        "paired_task_max_steps": 160,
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
