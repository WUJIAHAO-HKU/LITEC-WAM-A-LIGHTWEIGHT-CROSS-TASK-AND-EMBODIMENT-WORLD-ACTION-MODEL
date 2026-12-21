#!/usr/bin/env python3
"""Unplug calibration for bounded translation and rotation route steps."""

from __future__ import annotations

import run_phase612_rlbench_unplug_safe_step_calibration as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-rotation", "0.10",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase614-unplug-safe-pose-step-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "unplug_safe_pose_step": {
        "maximum_translation_step_m": 0.03,
        "maximum_rotation_step_rad": 0.10,
        "baseline_rotation_step_rad": 0.20,
        "calibration_acceptance": "4_of_4_successes_without_errors",
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
