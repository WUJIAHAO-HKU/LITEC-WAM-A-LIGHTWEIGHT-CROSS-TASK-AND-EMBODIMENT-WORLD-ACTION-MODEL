#!/usr/bin/env python3
"""Two-step learned action pulse after a policy-visible Plug terminal stall."""

from __future__ import annotations

import run_phase1109_rlbench_plug_world_action_screen as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    flag = "--trajectory-route-plug-dualview-action-max-steps"
    command[command.index(flag) + 1] = "2"
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1110-plug-world-action-pulse.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1110_plug_world_action_pulse": {
        "maximum_learned_action_steps": 2,
        "reason": "selection screen showed minimum terminal error after two proposals",
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
