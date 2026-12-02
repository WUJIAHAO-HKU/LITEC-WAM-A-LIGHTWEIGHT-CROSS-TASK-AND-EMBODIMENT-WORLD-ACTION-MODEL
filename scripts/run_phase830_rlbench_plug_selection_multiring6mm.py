#!/usr/bin/env python3
"""Train-derived two-dimensional Plug seating ring on selection episodes."""

from __future__ import annotations

import run_phase820_rlbench_plug_selection_trainonly_margin2mm as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-dwell-steps",
        "18",
        "--trajectory-route-plug-insertion-wiggle",
        "0.006",
        "--trajectory-route-plug-insertion-wiggle-2d",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase830-plug-selection-ring6mm.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase830_trainonly_ring_seating": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "terminal_extension_m": 0.002,
        "two_dimensional_ring_radius_m": 0.006,
        "search_dwell_steps": 18,
        "radius_derivation": (
            "rounded optimization-only 8-fold OOF mean terminal-position "
            "error of 0.00636 m"
        ),
        "optimization_only_oof_mean_position_error_m": 0.006359,
        "optimization_only_oof_p90_position_error_m": 0.011031,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
