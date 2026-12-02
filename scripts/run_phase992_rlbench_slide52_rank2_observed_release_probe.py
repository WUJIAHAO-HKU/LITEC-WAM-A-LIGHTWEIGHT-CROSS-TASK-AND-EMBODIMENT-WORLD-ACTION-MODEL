#!/usr/bin/env python3
"""Fixed-state causal probe of route-56 RGB-D-confirmed pose-held release."""

from __future__ import annotations

import run_phase991_rlbench_slide52_rank2_terminal_extension_probe as base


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
    "sparseroute-wam.rlbench-phase992-slide52-rank2-observed-release-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase992_slide_rank2_observed_release_probe": {
        "task": TASK,
        "seed": 730079,
        "retrieval_rank": 2,
        "selected_train_route": 56,
        "rgbd_release_displacement_threshold_m": 0.060,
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
