#!/usr/bin/env python3
"""Fixed-state probe: release route 56 as soon as RGB-D verifies 60 mm pull."""

from __future__ import annotations

import run_phase990_rlbench_slide52_rank2_forward_probe as base


TASK = base.TASK
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-route-indices",
        "56",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase993-slide52-rank2-threshold-release-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase993_slide_rank2_threshold_release_probe": {
        "task": TASK,
        "seed": 730079,
        "retrieval_rank": 2,
        "selected_train_route": 56,
        "rgbd_release_displacement_threshold_m": 0.060,
        "terminal_pull_extension_m": 0.0,
        "release_holds_current_ee_pose": True,
        "observed_release_route_indices": [56],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
