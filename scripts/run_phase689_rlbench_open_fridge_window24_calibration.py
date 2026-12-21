#!/usr/bin/env python3
"""Calibration for restoring OpenFridge's proven step-75 route switch."""

from __future__ import annotations

import run_phase685_rlbench_open_fridge_exact_recovery_gate as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-cursor-stall-window", "24",
    ]


runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase689-open-fridge-window24-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_fridge_window24_calibration": {
        "cursor_stall_window": 24,
        "target_first_switch_step": 75,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
