#!/usr/bin/env python3
"""Calibration giving each Plug alternate route enough execution time."""

from __future__ import annotations

import run_phase693_rlbench_plug_broad_alternate_calibration as base


runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    # The initial stalled route has already accumulated more than 60 stagnant
    # observations by step 74, so it still switches immediately.  Resetting the
    # counter then grants each fallback roughly one successful-episode horizon.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-stall-window", "60",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase695-plug-broad-alternate-window60-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_alternate_execution_horizon": {
        "initial_recovery_step": 74,
        "post_switch_stall_window": 60,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
