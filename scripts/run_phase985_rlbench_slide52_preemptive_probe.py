#!/usr/bin/env python3
"""Single fixed-state route-52 probe that switches before unsafe planning."""

from __future__ import annotations

import run_phase982_rlbench_slide52_cursor_recovery as base


TASK = base.TASK
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-task-stall-min-step",
        f"{TASK}=25",
        "--trajectory-route-observation-progress-cursor-stall-window",
        "8",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase985-slide52-preemptive-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase985_slide52_preemptive_causal_probe": {
        "task": TASK,
        "seed": 730079,
        "minimum_policy_step": 25,
        "cursor_stall_window": 8,
        "safety_basis": "trigger before repeatedly observed route-52 planning timeout",
        "trigger_source": "frozen train-only RGB-D progress plus cursor stall",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
