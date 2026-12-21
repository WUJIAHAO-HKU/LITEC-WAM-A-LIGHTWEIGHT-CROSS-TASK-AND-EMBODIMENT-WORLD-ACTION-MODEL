#!/usr/bin/env python3
"""Matched-route RGB-D Plug terminal servo on strict selection 64--71."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase841-plug-selection-visual-servo.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase841_matched_route_terminal_visual_servo": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "reference": "last visible successful socket-to-plug geometry of selected train route",
        "runtime_feedback": ["initial wrist RGB-D socket", "terminal wrist RGB-D held plug", "EE pose"],
        "maximum_step_m": 0.012,
        "maximum_total_offset_m": 0.015,
        "stable_residual_m": 0.0035,
        "stable_frames": 3,
        "maximum_servo_steps": 12,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
