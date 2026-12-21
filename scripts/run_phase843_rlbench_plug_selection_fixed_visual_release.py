#!/usr/bin/env python3
"""Matched-route Plug visual servo with a non-accumulating release pose."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
        "--trajectory-route-plug-terminal-fixed-release",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase843-plug-selection-fixed-visual-release.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase843_non_accumulating_visual_release": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase841_matched_route_terminal_visual_servo",
        "fix": "hold first aligned release pose instead of adding 1.5 mm every step",
        "maximum_step_m": 0.012,
        "maximum_total_offset_m": 0.015,
        "release_insertion_offset_m": 0.0015,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
