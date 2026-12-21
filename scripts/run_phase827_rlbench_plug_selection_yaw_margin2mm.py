#!/usr/bin/env python3
"""Evaluate the train-only Plug grasp-yaw adapter plus 2 mm terminal margin."""

from __future__ import annotations

import run_phase820_rlbench_plug_selection_trainonly_margin2mm as base


runner = base.runner
parent_policy_command = base.policy_command
YAW_ADAPTER = (
    runner.ROOT
    / "results/phase809_rlbench_plug_grasp_yaw/plug_grasp_yaw.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-grasp-yaw-adapter",
        str(YAW_ADAPTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase827-plug-selection-yaw-margin2mm.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase827_trainonly_yaw_margin2mm": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "grasp_yaw_adapter": str(YAW_ADAPTER),
        "grasp_yaw_trainable_parameters": 70,
        "terminal_extension_m": 0.002,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
