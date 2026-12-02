#!/usr/bin/env python3
"""Strict PutUmbrella gate for an observation-only settled-pose release fallback."""

from __future__ import annotations

import run_phase584_rlbench_put_post_release_retry_gate as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-release-settled-pose-fallback",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase600-put-settled-release-"
    f"{base.base.base.base.SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "settled_pose_release_fallback": {
        "task": "put_umbrella_in_umbrella_stand",
        "requires_closed_gripper_observation": True,
        "requires_train_calibrated_endpoint": True,
        "requires_stable_ee_dwell": True,
        "bypasses_only_legacy_wrist_signature": True,
        "simulator_privileged_state_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
