#!/usr/bin/env python3
"""Fixed-state causal probe of wrist-RGB-D-observed Slide axis alignment."""

from __future__ import annotations

import run_phase990_rlbench_slide52_rank2_forward_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-axis-route-indices",
        "56",
        "--trajectory-route-slide-observed-axis-min-displacement",
        "0.025",
        "--trajectory-route-slide-observed-release-route-indices",
        "56",
        "--trajectory-route-slide-observed-release-displacement",
        "0.065",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase999-slide52-rank2-observed-axis-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase999_slide_rank2_observed_axis_probe": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "selected_train_route": 56,
        "observed_axis_route_indices": [56],
        "axis_min_displacement_m": 0.025,
        "terminal_pull_extension_m": 0.0,
        "rgbd_release_displacement_threshold_m": 0.065,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
