#!/usr/bin/env python3
"""Diagnose and transplant the exact accepted Phase642 OpenFridge policy."""

from __future__ import annotations

import os


VARIANT = os.environ.get("PHASE765_VARIANT", "overlay").strip().lower()
if VARIANT == "legacy":
    import run_phase642_rlbench_open_fridge_progress_recovery_calibration as base
else:
    import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase641_rlbench_open_fridge_observation_progress/selected/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if VARIANT == "legacy":
        return command
    if VARIANT != "overlay":
        raise ValueError(f"unsupported Phase765 variant: {VARIANT}")
    # Last-value overrides intentionally reproduce Phase642's OpenFridge-only
    # global progress head inside the current Phase714 composite.
    return command + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint", str(CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-anchor-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "75",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase765-open-fridge-{VARIANT}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase765_exact_phase642_reproduction": {
        "variant": VARIANT,
        "checkpoint": str(CHECKPOINT),
        "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 75,
        "cursor_stall_window": 28,
        "incomplete_progress_threshold": 0.98,
        "open_fridge_exclusive_progress_configuration": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
