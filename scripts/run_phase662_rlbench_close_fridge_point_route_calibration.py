#!/usr/bin/env python3
"""Strict calibration for observation-stall CloseFridge PointRoute rescue."""

from __future__ import annotations

import os

import run_phase644_rlbench_strict_composite_v13 as base


TASK = "close_fridge"
CHECKPOINT = base.runner.ROOT / "results/phase661_rlbench_close_fridge_point_route/selected/route_best.pt"
CONFIGS = {
    "stall80_h4": {"window": 12, "threshold": 0.0081, "min_step": 80,
                   "horizon": 4, "cooldown": 20, "max_triggers": 3},
    "stall80_h8": {"window": 12, "threshold": 0.0081, "min_step": 80,
                   "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "stall120_h8": {"window": 12, "threshold": 0.0081, "min_step": 120,
                    "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "periodic80_h4": {"window": 2, "threshold": 1.0, "min_step": 80,
                      "horizon": 4, "cooldown": 40, "max_triggers": 4},
}
for _config in CONFIGS.values():
    _config.update({"limit_scale": 1.0, "action_scale": 1.0,
                    "progress_max_advance": 0.15})
VARIANT = os.environ.get("PHASE662_VARIANT", "stall80_h4")
if VARIANT not in CONFIGS:
    raise ValueError(f"unsupported Phase662 variant: {VARIANT}")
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
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase662-close-fridge-point-route-{VARIANT}-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_fridge_point_route_stall_recovery": {
        "checkpoint": str(CHECKPOINT), "variant": VARIANT, **CFG,
        "trigger_source": "optimization-only route progress and baseline failures after step 80",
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
