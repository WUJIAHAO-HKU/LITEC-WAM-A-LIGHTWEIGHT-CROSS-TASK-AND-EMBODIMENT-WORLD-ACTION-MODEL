#!/usr/bin/env python3
"""Restore OpenFridge's accepted recovery without progress anchoring."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
VARIANT = os.environ.get("PHASE761_VARIANT", "exact")
CONFIGS = {
    "exact": {"candidates": 3, "window": 28, "min_step": 75, "threshold": 0.98},
    "fast": {"candidates": 5, "window": 12, "min_step": 50, "threshold": 1.0},
}
if VARIANT not in CONFIGS:
    raise ValueError(f"unsupported Phase761 variant: {VARIANT}")
config = CONFIGS[VARIANT]
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    return command + [
        "--trajectory-route-max-candidates", str(config["candidates"]),
        "--trajectory-route-observation-progress-anchor-tasks",
        "slide_cabinet_open", "close_fridge",
        "--trajectory-route-observation-progress-cursor-stall-window", str(config["window"]),
        "--trajectory-route-observation-progress-task-stall-min-step",
        f"{TASK}={config['min_step']}",
        "--trajectory-route-observation-progress-task-incomplete-threshold",
        f"{TASK}={config['threshold']}",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase761-open-fridge-deanchor-{VARIANT}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase761_open_fridge_deanchored_recovery": {
        "variant": VARIANT, **config,
        "observation_progress_anchor_enabled_for_open_fridge": False,
        "observation_progress_cursor_stall_recovery_enabled": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__": runner.main()
