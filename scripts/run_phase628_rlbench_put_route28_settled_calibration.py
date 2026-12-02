#!/usr/bin/env python3
"""Put calibration gate for route-masked settled-pose release."""

from __future__ import annotations

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-release-settled-pose-fallback",
        "--trajectory-route-put-release-settled-pose-fallback-route-indices", "28",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase628-put-route28-settled-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_route_reliability_release": {
        "task": TASK,
        "optimization_only_route_indices": [28],
        "requires_closed_gripper_observation": True,
        "requires_train_calibrated_endpoint": True,
        "requires_stable_ee_dwell": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
