#!/usr/bin/env python3
"""Calibration for Plug forced cursor-stall alternate-route recovery."""

from __future__ import annotations

import run_phase672_rlbench_plug_progress_recovery_calibration as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # Successful Plug gates finish before step 74. Treat every later terminal
    # cursor as incomplete so a failed insertion may try another train route.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-incomplete-threshold", "1.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase677-plug-forced-cursor-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_forced_cursor_recovery": {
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
