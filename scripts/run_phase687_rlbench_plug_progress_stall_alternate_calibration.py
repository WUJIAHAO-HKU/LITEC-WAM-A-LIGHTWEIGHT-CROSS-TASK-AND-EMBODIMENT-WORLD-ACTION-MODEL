#!/usr/bin/env python3
"""Calibration for Plug observation-progress stall alternate-route recovery."""

from __future__ import annotations

import run_phase677_rlbench_plug_forced_cursor_recovery_calibration as base


TASK = "plug_charger_in_power_supply"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # Plug's route cursor continues to advance numerically at the terminal
    # pose, so cursor-stall cannot fire. The learned visual progress saturates
    # instead and supplies the non-privileged recovery trigger.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-stall-recovery",
        "--trajectory-route-observation-progress-stall-recovery-tasks", TASK,
        "--trajectory-route-observation-progress-stall-window", "20",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase687-plug-progress-stall-alternate-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_visual_progress_stall_alternate_routes": {
        "stall_window": 20,
        "minimum_policy_step": 74,
        "maximum_train_only_candidates": 3,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
