#!/usr/bin/env python3
"""Four-way calibration sweep for a learned ToiletSeatUp action head."""

from __future__ import annotations

import os

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "toilet_seat_up"
CHECKPOINT = base.runner.ROOT / "results/phase653_rlbench_toilet_up_point_route/selected/route_best.pt"
CONFIGS = {
    "early": {"window": 2, "threshold": 1.0, "min_step": 28,
              "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "terminal": {"window": 2, "threshold": 1.0, "min_step": 40,
                 "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "dual": {"window": 2, "threshold": 1.0, "min_step": 28,
             "horizon": 4, "cooldown": 12, "max_triggers": 2},
    "stall": {"window": 12, "threshold": 0.0081, "min_step": 40,
              "horizon": 4, "cooldown": 20, "max_triggers": 3},
}
for _config in CONFIGS.values():
    _config.update({"limit_scale": 1.0, "action_scale": 1.0,
                    "progress_max_advance": 0.15})
VARIANT = os.environ.get("PHASE654_VARIANT", "terminal")
if VARIANT not in CONFIGS:
    raise ValueError(f"unsupported Phase654 variant: {VARIANT}")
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
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase654-toilet-up-point-route-{VARIANT}-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "toilet_up_point_route_correction": {
        "checkpoint": str(CHECKPOINT), "variant": VARIANT, **CFG,
        "threshold_source": "optimization_episodes_0_63_and_baseline_failure_step_distribution",
        "optimization_median_trajectory_steps": 184.0,
        "optimization_median_gripper_transition_step": 101.0,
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
