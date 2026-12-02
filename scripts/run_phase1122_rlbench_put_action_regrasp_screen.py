#!/usr/bin/env python3
"""Selection screen combining world-predicted regrasp and action pulses."""

from __future__ import annotations

import run_phase1121_rlbench_put_action_head_carry_screen as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-regrasp",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1122-put-action-regrasp-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1122_put_world_action_regrasp": {
        "screen_seed": 730064,
        "trigger": "frozen_dualview_phase0_at_release",
        "maximum_regrasps": 1,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
