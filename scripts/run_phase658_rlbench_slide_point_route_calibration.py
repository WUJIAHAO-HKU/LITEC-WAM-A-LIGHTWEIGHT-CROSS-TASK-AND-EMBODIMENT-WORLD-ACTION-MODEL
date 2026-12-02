#!/usr/bin/env python3
"""Calibration sweep for a learned SlideCabinetOpen action head."""

from __future__ import annotations

import os

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "slide_cabinet_open"
CHECKPOINT = base.runner.ROOT / "results/phase657_rlbench_slide_point_route/selected/route_best.pt"
CONFIGS = {
    "early": {"window": 2, "threshold": 1.0, "min_step": 20,
              "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "contact": {"window": 2, "threshold": 1.0, "min_step": 32,
                "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "dual": {"window": 2, "threshold": 1.0, "min_step": 20,
             "horizon": 4, "cooldown": 12, "max_triggers": 2},
    "stall": {"window": 12, "threshold": 0.0081, "min_step": 30,
              "horizon": 4, "cooldown": 20, "max_triggers": 3},
}
for _config in CONFIGS.values():
    _config.update({"limit_scale": 1.0, "action_scale": 1.0,
                    "progress_max_advance": 0.15})
VARIANT = os.environ.get("PHASE658_VARIANT", "contact")
if VARIANT not in CONFIGS:
    raise ValueError(f"unsupported Phase658 variant: {VARIANT}")
CFG = CONFIGS[VARIANT]

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", str(CFG["window"]),
        "--keypose-route-threshold", str(CFG["threshold"]),
        "--keypose-route-min-step", str(CFG["min_step"]),
        "--keypose-route-horizon", str(CFG["horizon"]),
        "--keypose-route-cooldown", str(CFG["cooldown"]),
        "--keypose-route-max-triggers", str(CFG["max_triggers"]),
        "--keypose-route-limit-scale", str(CFG["limit_scale"]),
        "--keypose-route-action-scale", str(CFG["action_scale"]),
        "--keypose-route-progress-max-advance", str(CFG["progress_max_advance"]),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase658-slide-point-route-{VARIANT}-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_point_route_correction": {
        "checkpoint": str(CHECKPOINT), "variant": VARIANT, **CFG,
        "threshold_source": "optimization_episodes_0_63_and_baseline_failure_step_distribution",
        "optimization_median_trajectory_steps": 127.0,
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
