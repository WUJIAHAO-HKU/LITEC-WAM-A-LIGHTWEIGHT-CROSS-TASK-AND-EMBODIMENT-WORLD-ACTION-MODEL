#!/usr/bin/env python3
"""Action-neutral terminal RGB-D diagnostics on Plug selection 64--71."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-rgbd-diagnostics",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase840-plug-selection-rgbd-diagnostics.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase840_action_neutral_rgbd_diagnostics": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "changes_actions": False,
        "logged_modalities": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
