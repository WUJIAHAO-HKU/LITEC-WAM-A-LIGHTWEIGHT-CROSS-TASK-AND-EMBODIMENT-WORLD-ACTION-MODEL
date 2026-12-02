#!/usr/bin/env python3
"""Screen observable body-fallback attachment retry on a failed PutUmbrella state."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-body-attachment-retry",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase914-put-body-attachment-retry-seed73.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase914_put_body_attachment_retry_screen": {
        "task": TASK,
        "seed": 730073,
        "baseline_success": False,
        "baseline_attachment_rejection": "missing_initial_rgbd_grasp",
        "observable_body_center_fallback": True,
        "maximum_retry_count": 1,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
