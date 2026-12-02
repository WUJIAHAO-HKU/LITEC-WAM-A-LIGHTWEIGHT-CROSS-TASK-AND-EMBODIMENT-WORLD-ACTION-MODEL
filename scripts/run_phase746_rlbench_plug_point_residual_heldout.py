#!/usr/bin/env python3
"""Heldout development gate for route-progress-conditioned Plug residual."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "plug_charger_in_power_supply"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase645_rlbench_plug_point_route/selected/route_best.pt"
)
VARIANT = os.environ.get("PHASE745_VARIANT", "w025")
WEIGHTS = {"w025": 0.25, "w050": 0.5}
if VARIANT not in WEIGHTS:
    raise ValueError(f"unsupported Phase745 variant: {VARIANT}")
RESIDUAL_WEIGHT = WEIGHTS[VARIANT]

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
        "--keypose-route-window", "2",
        "--keypose-route-threshold", "1.0",
        "--keypose-route-min-step", "12",
        "--keypose-route-horizon", "4",
        "--keypose-route-cooldown", "0",
        "--keypose-route-max-triggers", "8",
        "--keypose-route-action-scale", "1.0",
        "--hybrid-point-route-residual-tasks", TASK,
        "--hybrid-point-route-residual-weight", str(RESIDUAL_WEIGHT),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730076, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase746-plug-point-residual-heldout-{VARIANT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_route_progress_point_residual": {
        "checkpoint": str(CHECKPOINT),
        "variant": VARIANT,
        "point_route_action_scale": 1.0,
        "residual_weight": RESIDUAL_WEIGHT,
        "start_policy_step": 12,
        "macro_horizon": 4,
        "maximum_triggers": 8,
        "maximum_closed_loop_steps": 32,
        "progress_coordinate": "live_trajectory_route_cursor",
        "base_route_advances_during_residual": True,
        "base_route_gripper_preserved": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
