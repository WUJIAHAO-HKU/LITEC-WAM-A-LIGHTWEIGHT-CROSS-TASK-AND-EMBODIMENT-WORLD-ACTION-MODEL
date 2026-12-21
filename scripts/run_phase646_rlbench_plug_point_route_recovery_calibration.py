#!/usr/bin/env python3
"""Calibration gate for a learned Plug PointRoute invoked only on EE stagnation."""

from __future__ import annotations

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "plug_charger_in_power_supply"
CHECKPOINT = (
    base.runner.ROOT / "results/phase645_rlbench_plug_point_route/selected/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", "12",
        "--keypose-route-threshold", "0.0081",
        "--keypose-route-min-step", "77",
        "--keypose-route-horizon", "4",
        "--keypose-route-cooldown", "20",
        "--keypose-route-max-triggers", "3",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase646-plug-point-route-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_point_route_stagnation_recovery": {
        "checkpoint": str(CHECKPOINT),
        "window_steps": 12,
        "translation_threshold_m": 0.0081,
        "minimum_policy_step": 77,
        "recovery_horizon": 4,
        "maximum_triggers": 3,
        "threshold_source": "optimization_episodes_0_63_window12_p01_and_length_median",
        "optimization_median_trajectory_steps": 192.0,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
