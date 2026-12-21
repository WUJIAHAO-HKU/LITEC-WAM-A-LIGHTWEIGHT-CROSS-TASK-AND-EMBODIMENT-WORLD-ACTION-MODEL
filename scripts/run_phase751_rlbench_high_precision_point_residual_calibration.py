#!/usr/bin/env python3
"""Strict 72--75 calibration for one Phase749 task/horizon residual."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


SHORT = os.environ.get("PHASE751_TASK", "plug")
HORIZON = int(os.environ.get("PHASE751_HORIZON", "2"))
WEIGHT = float(os.environ.get("PHASE751_WEIGHT", "0.25"))
WINDOW = int(os.environ.get("PHASE751_WINDOW", "2"))
THRESHOLD = float(os.environ.get("PHASE751_THRESHOLD", "1.0"))
MIN_STEP = int(os.environ.get("PHASE751_MIN_STEP", "12"))
COOLDOWN = int(os.environ.get("PHASE751_COOLDOWN", "0"))
MAX_TRIGGERS = int(os.environ.get("PHASE751_MAX_TRIGGERS", str(32 // HORIZON)))
TASKS = {
    "plug": "plug_charger_in_power_supply",
    "put": "put_umbrella_in_umbrella_stand",
}
if SHORT not in TASKS:
    raise ValueError(f"unsupported Phase751 task: {SHORT}")
if HORIZON not in (2, 4):
    raise ValueError(f"unsupported Phase751 horizon: {HORIZON}")
if not 0.0 < WEIGHT <= 1.0:
    raise ValueError(f"unsupported Phase751 weight: {WEIGHT}")

TASK = TASKS[SHORT]
CHECKPOINT = (
    base.runner.ROOT
    / f"results/phase749_rlbench_high_precision_point_route/selected_{SHORT}_h{HORIZON}/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(
        runner.ROOT / "scripts/run_eiwam_rlbench_phase745_candidate.py"
    )
    return command + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", str(WINDOW),
        "--keypose-route-threshold", str(THRESHOLD),
        "--keypose-route-min-step", str(MIN_STEP),
        "--keypose-route-horizon", str(HORIZON),
        "--keypose-route-cooldown", str(COOLDOWN),
        "--keypose-route-max-triggers", str(MAX_TRIGGERS),
        "--keypose-route-action-scale", "1.0",
        "--hybrid-point-route-residual-tasks", TASK,
        "--hybrid-point-route-residual-weight", str(WEIGHT),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase751-{SHORT}-h{HORIZON}-w{WEIGHT:.2f}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase751_high_precision_point_residual": {
        "task": TASK,
        "checkpoint": str(CHECKPOINT),
        "horizon": HORIZON,
        "residual_weight": WEIGHT,
        "trigger_window": WINDOW,
        "trigger_threshold_m": THRESHOLD,
        "start_policy_step": MIN_STEP,
        "trigger_cooldown": COOLDOWN,
        "maximum_triggers": MAX_TRIGGERS,
        "maximum_closed_loop_steps": MAX_TRIGGERS * HORIZON,
        "progress_coordinate": "live_trajectory_route_cursor",
        "base_route_advances_during_residual": True,
        "base_route_gripper_preserved": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
