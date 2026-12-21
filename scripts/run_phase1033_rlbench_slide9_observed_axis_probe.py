#!/usr/bin/env python3
"""Probe episode9 terminal alignment plus visually observed drawer axis."""

from __future__ import annotations

import run_phase1032_rlbench_slide9_terminal_priority_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-axis-route-indices",
        "9",
        "--trajectory-route-slide-observed-axis-min-displacement",
        "0.025",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1033-slide9-observed-axis.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1033_slide9_observed_axis": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "axis_source": "online_handle_displacement",
        "axis_lock_threshold_m": 0.025,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
