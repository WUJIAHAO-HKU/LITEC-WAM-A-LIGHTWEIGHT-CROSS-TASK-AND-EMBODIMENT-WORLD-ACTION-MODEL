#!/usr/bin/env python3
"""Calibration gate for route-progress-conditioned dense Plug PointRoute."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "plug_charger_in_power_supply"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase645_rlbench_plug_point_route/selected/route_best.pt"
)
VARIANT = os.environ.get("PHASE743_VARIANT", "w100")
WEIGHTS = {"w050": 0.5, "w100": 1.0}
if VARIANT not in WEIGHTS:
    raise ValueError(f"unsupported Phase743 variant: {VARIANT}")
ACTION_SCALE = WEIGHTS[VARIANT]

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(
        runner.ROOT / "scripts/run_eiwam_rlbench_phase743_candidate.py"
    )
    return command + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", "2",
        "--keypose-route-threshold", "1.0",
        "--keypose-route-min-step", "12",
        "--keypose-route-horizon", "4",
        "--keypose-route-cooldown", "0",
        "--keypose-route-max-triggers", "8",
        "--keypose-route-action-scale", str(ACTION_SCALE),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase743-plug-route-progress-point-route-{VARIANT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_route_progress_point_route": {
        "checkpoint": str(CHECKPOINT),
        "variant": VARIANT,
        "action_scale": ACTION_SCALE,
        "start_policy_step": 12,
        "macro_horizon": 4,
        "maximum_triggers": 8,
        "maximum_closed_loop_steps": 32,
        "progress_coordinate": "live_trajectory_route_cursor",
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
