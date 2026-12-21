#!/usr/bin/env python3
"""Screen the train-only endpoint grasp adapter on failed PutUmbrella seed 73."""

from __future__ import annotations

from pathlib import Path

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


TASK = "put_umbrella_in_umbrella_stand"
ENDPOINT_ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase802_rlbench_put_endpoint_adapter/put_endpoint_adapter.npz"
)
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-adapter",
        str(ENDPOINT_ADAPTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase915-put-endpoint-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase915_put_endpoint_screen": {
        "task": TASK,
        "seed": 730073,
        "baseline_success": False,
        "adapter": str(ENDPOINT_ADAPTER),
        "adapter_parameter_count": 216,
        "activation": "put_task_and_ordinary_handle_detector_missing",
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
