#!/usr/bin/env python3
"""Probe terminal alignment plus RGB-D-triggered release before cursor release."""

from __future__ import annotations

import run_phase1032_rlbench_slide9_terminal_priority_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-route-indices",
        "9",
        "--trajectory-route-slide-observed-release-displacement",
        "0.060",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1034-slide9-observed-release.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1034_slide9_observed_release": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "release_source": "wrist_rgbd_handle_displacement",
        "release_threshold_m": 0.060,
        "release_at_live_pose": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
