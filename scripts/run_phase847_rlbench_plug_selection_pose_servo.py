#!/usr/bin/env python3
"""Matched-route Plug position-and-orientation RGB-D servo selection."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
        "--trajectory-route-plug-terminal-fixed-release",
        "--trajectory-route-plug-terminal-orientation-servo",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase847-plug-selection-pose-servo.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase847_matched_route_terminal_pose_servo": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "position_reference": "matched train route socket-to-plug RGB-D delta",
        "orientation_reference": "matched train route trimmed Plug PCA frame",
        "runtime_feedback": ["initial wrist RGB-D socket", "terminal wrist RGB-D plug", "EE pose"],
        "maximum_translation_step_m": 0.012,
        "maximum_translation_offset_m": 0.015,
        "maximum_orientation_step_rad": 0.12,
        "position_stability_m": 0.0035,
        "orientation_stability_rad": 0.05,
        "stable_frames": 3,
        "maximum_servo_steps": 20,
        "non_accumulating_release": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
