#!/usr/bin/env python3
"""Single fixed-state route-52 probe with progress-gated one-recovery behavior."""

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
        "--trajectory-route-observation-progress-task-incomplete-threshold",
        f"{TASK}=0.90",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase986-slide52-one-recovery-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase986_slide52_progress_gated_recovery": {
        "task": TASK,
        "seed": 730079,
        "minimum_policy_step": 25,
        "cursor_stall_window": 8,
        "incomplete_threshold": 0.90,
        "threshold_basis": "permit initial 0.067 stall; preserve 0.958 pull phase",
        "trigger_source": "frozen train-only RGB-D progress plus cursor stall",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
