#!/usr/bin/env python3
"""Put candidate with fail-closed RGB-D body attachment verification."""

from __future__ import annotations

import run_phase793_rlbench_put_statebank_sparse_yaw_retry as yaw_retry


runner = yaw_retry.runner
parent_policy_command = yaw_retry.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-body-attachment-retry",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase794-put-statebank-body-attachment.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase794_fail_closed_body_attachment_verification": {
        "state_bank": str(yaw_retry.retry.sparse.STATE_BANK),
        "parent_candidate": "phase793_sparse_yaw_retry",
        "fallback_reference": "ordinary front RGB-D folded-umbrella body centre",
        "activation": "small handle unavailable and body remains near initial pose after lift",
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
