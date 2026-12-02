#!/usr/bin/env python3
"""Put candidate with the 54-parameter pixel fallback for missing handles."""

from __future__ import annotations

from pathlib import Path

import run_phase794_rlbench_put_statebank_body_attachment as body


runner = body.runner
parent_policy_command = body.policy_command
PIXEL_ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase801_rlbench_put_sparse_pixel_adapter/put_sparse_pixel_adapter.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-sparse-pixel-adapter",
        str(PIXEL_ADAPTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase801-put-statebank-handle-fallback-pixel.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase801_missing_handle_pixel_fallback": {
        "state_bank": str(body.yaw_retry.retry.sparse.STATE_BANK),
        "artifact": str(PIXEL_ADAPTER),
        "adapter_parameter_count": 54,
        "requires_missing_handle": True,
        "activation_route_offset_m": 0.10,
        "pixel_blend_weight": 1.0,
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
    if not PIXEL_ADAPTER.exists():
        raise FileNotFoundError(PIXEL_ADAPTER)
    runner.main()
