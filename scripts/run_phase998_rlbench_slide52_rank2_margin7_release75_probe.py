#!/usr/bin/env python3
"""Fixed-state midpoint probe: 7 mm pull margin and 75 mm release gate."""

from __future__ import annotations

import run_phase991_rlbench_slide52_rank2_terminal_extension_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-pull-extension",
        "0.007",
        "--trajectory-route-slide-observed-release-route-indices",
        "56",
        "--trajectory-route-slide-observed-release-displacement",
        "0.075",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase998-slide52-rank2-margin7-release75-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase998_slide_rank2_margin7_release75_probe": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "selected_train_route": 56,
        "terminal_pull_extension_m": 0.007,
        "rgbd_release_displacement_threshold_m": 0.075,
        "defer_demonstrated_release_until_threshold": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
