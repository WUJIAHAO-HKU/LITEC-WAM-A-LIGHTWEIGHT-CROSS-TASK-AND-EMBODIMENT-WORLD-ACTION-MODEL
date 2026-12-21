#!/usr/bin/env python3
"""Calibration for Plug visual-stall recovery with a robust progress delta."""

from __future__ import annotations

import run_phase687_rlbench_plug_progress_stall_alternate_calibration as base


TASK = "plug_charger_in_power_supply"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # Successful Plug episodes finish before step 74.  After that point,
    # require a large visual-progress improvement to reset the stall timer;
    # terminal oscillation should therefore activate a train-only alternate.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-stall-min-delta", "1.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase691-plug-large-delta-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_visual_progress_large_delta_recovery": {
        "stall_window": 20,
        "stall_min_delta": 1.0,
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
