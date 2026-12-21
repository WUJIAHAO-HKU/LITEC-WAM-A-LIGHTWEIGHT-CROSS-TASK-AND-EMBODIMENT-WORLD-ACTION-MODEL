#!/usr/bin/env python3
"""Phase788 sparse-body route plus observation-gated post-release retry."""

from __future__ import annotations

import run_phase788_rlbench_put_statebank_sparse_body as sparse


runner = sparse.runner
parent_policy_command = sparse.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-post-release-retry",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase792-put-statebank-sparse-retry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase792_observation_gated_post_release_retry": {
        "state_bank": str(sparse.STATE_BANK),
        "parent_candidate": "phase788_sparse_body",
        "activation": "authorized release followed by an open-gripper policy observation",
        "failure_observation": "front RGB-D umbrella body remains geometrically observable",
        "maximum_retries": 1,
        "route_and_adapter_episode_indices": [0, 63],
        "development_episode_indices": [72, 79],
        "paired_task_max_steps": 160,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
