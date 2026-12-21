#!/usr/bin/env python3
"""Frozen held-object Plug SE(3) servo plus bounded insertion push."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-visual-servo",
        "--trajectory-route-plug-terminal-fixed-release",
        "--trajectory-route-plug-terminal-frozen-object-pose-servo",
        "--trajectory-route-plug-terminal-max-total", "0.03",
        "--trajectory-route-plug-terminal-postalign-push",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase853-plug-selection-se3-push.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase853_frozen_object_se3_bounded_push": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "observation_window_frames": 5,
        "frozen_runtime_geometry": ["held Plug centre in EE frame", "Plug PCA frame in EE frame"],
        "target_geometry": "matched train-route socket-to-Plug pose",
        "maximum_total_orientation_correction_rad": 0.35,
        "maximum_orientation_step_rad": 0.12,
        "maximum_translation_step_m": 0.012,
        "maximum_translation_offset_m": 0.03,
        "post_alignment_push_m": 0.006,
        "post_alignment_push_steps": 6,
        "push_direction": "matched train-route insertion direction",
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
