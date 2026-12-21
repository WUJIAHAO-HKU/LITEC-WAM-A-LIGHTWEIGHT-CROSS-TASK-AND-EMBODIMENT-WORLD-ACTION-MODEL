#!/usr/bin/env python3
"""Robust frozen matched-route Plug 6D pose servo selection."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
        "--trajectory-route-plug-terminal-fixed-release",
        "--trajectory-route-plug-terminal-frozen-orientation-servo",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase849-plug-selection-frozen-pose-servo.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase849_robust_frozen_terminal_pose_servo": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "position_reference": "matched train route socket-to-plug RGB-D delta",
        "orientation_reference": "matched train route trimmed Plug PCA frame",
        "orientation_estimation_frames": 5,
        "orientation_target_frozen_after_estimation": True,
        "maximum_total_orientation_correction_rad": 0.35,
        "maximum_orientation_step_rad": 0.12,
        "coupled_se3_translation": True,
        "maximum_translation_step_m": 0.012,
        "maximum_translation_offset_m": 0.015,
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
