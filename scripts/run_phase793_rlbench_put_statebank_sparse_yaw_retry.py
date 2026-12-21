#!/usr/bin/env python3
"""Sparse-body Put route with RGB-D grasp yaw and post-release retry."""

from __future__ import annotations

import run_phase792_rlbench_put_statebank_sparse_retry as retry


runner = retry.runner
parent_policy_command = retry.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-grasp-yaw-alignment",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase793-put-statebank-sparse-yaw-retry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase793_rgbd_grasp_yaw_alignment": {
        "state_bank": str(retry.sparse.STATE_BANK),
        "parent_candidate": "phase792_sparse_retry",
        "alignment_source": "ordinary front RGB-D folded-umbrella body axis",
        "maximum_yaw_correction_rad": 1.05,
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
