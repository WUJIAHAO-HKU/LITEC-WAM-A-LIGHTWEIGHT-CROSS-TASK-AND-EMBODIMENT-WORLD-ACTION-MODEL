#!/usr/bin/env python3
"""Calibration for PutUmbrella forced cursor-stall alternate-route recovery."""

from __future__ import annotations

import run_phase674_rlbench_put_progress_recovery_calibration as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-incomplete-threshold", "1.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase679-put-forced-cursor-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_forced_cursor_recovery": {
        "minimum_policy_step": 74,
        "incomplete_progress_threshold": 1.0,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
