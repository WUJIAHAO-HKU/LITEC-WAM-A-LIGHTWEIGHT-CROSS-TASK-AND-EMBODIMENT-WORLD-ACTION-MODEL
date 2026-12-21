#!/usr/bin/env python3
"""Known-success seed66 screen for the learned Plug terminal correction."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


runner = base.runner
runner.SEEDS = (730066,)
parent_policy_command = runner.policy_command
KEYPOINT = (
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)
CORRECTION = (
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1294_rlbench_plug_terminal_endpoint_correction/"
    "plug_terminal_endpoint_correction.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-front-keypoint", KEYPOINT,
        "--trajectory-route-plug-front-keypoint-max-correction", "0.015",
        "--trajectory-route-plug-terminal-endpoint-correction", CORRECTION,
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1295-plug-terminal-correction-seed66.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1295_terminal_correction_screen": {
        "episode_indices": [66, 66],
        "baseline_phase1262_success": True,
        "keypoint_checkpoint": KEYPOINT,
        "terminal_correction_checkpoint": CORRECTION,
        "terminal_correction_parameters": 471555,
        "cross_validated_last8_mean_mm": 2.249386,
        "maximum_correction_m": 0.015,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
