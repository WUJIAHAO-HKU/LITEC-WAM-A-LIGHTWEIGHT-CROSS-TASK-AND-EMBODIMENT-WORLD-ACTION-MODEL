#!/usr/bin/env python3
"""Fixed-state boundary probe: release the 10 mm margin route at 78 mm."""

from __future__ import annotations

import run_phase996_rlbench_slide52_rank2_deferred_release_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-displacement",
        "0.078",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase997-slide52-rank2-release78-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase997_slide_rank2_release78_probe": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "selected_train_route": 56,
        "terminal_pull_extension_m": 0.010,
        "rgbd_release_displacement_threshold_m": 0.078,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
