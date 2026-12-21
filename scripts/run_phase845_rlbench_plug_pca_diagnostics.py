#!/usr/bin/env python3
"""Action-neutral Plug PCA diagnostics on two selection episodes."""

from __future__ import annotations

import run_phase840_rlbench_plug_selection_rgbd_diagnostics as base


runner = base.runner
runner.SEEDS = (730064, 730065)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase845-plug-pca-diagnostics.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase845_action_neutral_terminal_pca": {
        "episode_indices": [64, 65],
        "maximum_train_episode_index": 63,
        "changes_actions": False,
        "logged_modalities": ["wrist_rgbd", "front_rgbd", "ee_pose"],
        "logged_geometry": "trimmed principal frame of dark plug ROI",
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
