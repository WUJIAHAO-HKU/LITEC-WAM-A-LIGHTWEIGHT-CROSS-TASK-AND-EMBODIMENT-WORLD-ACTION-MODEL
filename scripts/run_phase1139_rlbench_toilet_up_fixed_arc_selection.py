#!/usr/bin/env python3
"""Verified fixed-state selection of the 30 mm train-fitted toilet arc."""

from __future__ import annotations

import run_phase1138_rlbench_toilet_up_fixed_selection as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-seat-arc-extension", "0.030",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1139-toilet-up-fixed-arc-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1139_train_fitted_toilet_arc": {
        "terminal_arc_extension_m": 0.030,
        "fit": "3-D PCA plane plus least-squares circle",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
