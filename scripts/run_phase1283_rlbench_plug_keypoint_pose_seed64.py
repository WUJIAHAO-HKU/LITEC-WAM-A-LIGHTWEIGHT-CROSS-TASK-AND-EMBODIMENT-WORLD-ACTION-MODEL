#!/usr/bin/env python3
"""Protocol-safe screen of train-only Plug endpoint XYZ plus orientation."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = runner.policy_command
CHECKPOINT = (
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1282_rlbench_plug_keypoint_orientation/plug_front_keypoint.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-front-keypoint",
        CHECKPOINT,
        "--trajectory-route-plug-front-keypoint-max-correction",
        "0.015",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1283-plug-keypoint-pose-seed64.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1283_plug_keypoint_pose_screen": {
        "episode_indices": [64, 64],
        "maximum_train_episode_index": 63,
        "checkpoint": CHECKPOINT,
        "neural_parameter_count": 178699,
        "orientation_calibration_parameters": 70,
        "train_only_orientation_mean_deg": 1.3173,
        "train_only_orientation_p90_deg": 3.0037,
        "maximum_orientation_correction_rad": 0.35,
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
