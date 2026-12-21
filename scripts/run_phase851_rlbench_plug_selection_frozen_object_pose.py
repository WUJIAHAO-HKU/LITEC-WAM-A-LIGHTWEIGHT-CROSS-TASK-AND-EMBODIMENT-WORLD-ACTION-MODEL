#!/usr/bin/env python3
"""Frozen held-object-transform Plug SE(3) servo selection."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
        "--trajectory-route-plug-terminal-fixed-release",
        "--trajectory-route-plug-terminal-frozen-object-pose-servo",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase851-plug-selection-frozen-object-pose.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase851_frozen_held_object_transform_servo": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "observation_window_frames": 5,
        "frozen_runtime_geometry": ["held Plug centre in EE frame", "Plug PCA frame in EE frame"],
        "target_geometry": "matched train-route socket-to-Plug pose",
        "coupled_se3_target": True,
        "maximum_total_orientation_correction_rad": 0.35,
        "maximum_orientation_step_rad": 0.12,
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
