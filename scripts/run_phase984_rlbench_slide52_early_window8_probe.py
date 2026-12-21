#!/usr/bin/env python3
"""Single fixed-state Slide route-52 probe with an eight-frame stall window."""

from __future__ import annotations

import run_phase983_rlbench_slide52_early_probe as base


TASK = base.TASK
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-cursor-stall-window",
        "8",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase984-slide52-window8-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase984_slide52_window8_causal_probe": {
        "task": TASK,
        "seed": 730079,
        "minimum_policy_step": 40,
        "cursor_stall_window": 8,
        "trigger_source": "frozen train-only RGB-D progress plus cursor stall",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
