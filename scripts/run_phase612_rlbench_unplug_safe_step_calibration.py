#!/usr/bin/env python3
"""Unplug calibration gate for a smaller collision-safe route step."""

from __future__ import annotations

import run_phase596_rlbench_strict_composite_v4 as base


TASK = "unplug_charger"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-step", "0.03",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase612-unplug-safe-step-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "unplug_safe_step": {
        "maximum_translation_step_m": 0.03,
        "baseline_maximum_translation_step_m": 0.04,
        "calibration_acceptance": "4_of_4_successes_without_errors",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
