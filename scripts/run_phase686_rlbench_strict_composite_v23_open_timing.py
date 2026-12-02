#!/usr/bin/env python3
"""MT15 replay with accepted Close recovery and exact Open recovery timing."""

from __future__ import annotations

import run_phase681_rlbench_strict_composite_v21 as base


OPEN = "open_fridge"
SLIDE = "slide_cabinet_open"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-anchor-tasks", SLIDE,
        "--trajectory-route-observation-progress-task-stall-min-step", f"{OPEN}=75",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase686-strict-composite-v23-open-timing.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_fridge_exact_recovery_timing": {
        "anchor_tasks": [SLIDE],
        "open_fridge_stall_min_step": 75,
        "source_gate": "results/phase685_rlbench_open_fridge_exact_recovery_gate",
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
