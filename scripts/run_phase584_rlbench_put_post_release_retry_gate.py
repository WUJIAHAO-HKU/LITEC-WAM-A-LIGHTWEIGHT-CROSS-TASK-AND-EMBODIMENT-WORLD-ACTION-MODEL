#!/usr/bin/env python3
"""Strict PutUmbrella gate with one observation-driven post-release reroute."""

from __future__ import annotations

import run_phase582_rlbench_put_decoupled_visual_gate as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-post-release-retry",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase584-put-post-release-retry-{base.base.base.SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "post_release_retry": {
        "maximum_attempts": 1,
        "trigger": "authorized_release_then_open_gripper_and_visible_umbrella_body",
        "observation_only": True,
    },
}


if __name__ == "__main__":
    runner.main()
