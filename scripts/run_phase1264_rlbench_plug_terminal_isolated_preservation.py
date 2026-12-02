#!/usr/bin/env python3
"""Paired preservation for terminal-isolated final-insertion correction."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


runner = base.runner
runner.SEEDS = (730072, 730077)
parent_policy_command = runner.policy_command
CHECKPOINT = (
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1260_rlbench_plug_final_pose_keypoint/plug_front_keypoint.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-front-keypoint",
        CHECKPOINT,
        "--trajectory-route-plug-front-keypoint-max-correction",
        "0.015",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1264-plug-terminal-isolated-preservation.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1264_terminal_isolated_preservation": {
        "episode_indices": [72, 77],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase913 composite via phase1100 rank0",
        "keypoint_checkpoint": CHECKPOINT,
        "keypoint_parameter_count": 178699,
        "train_only_four_fold_endpoint_mean_mm": 2.7853,
        "train_only_four_fold_endpoint_p90_mm": 4.8091,
        "final_insertion_supervision": "waypoint3",
        "maximum_correction_m": 0.015,
        "selection_successes": 2,
        "selection_trials": 8,
        "selection_new_success_seeds": [730065],
        "selection_lost_success_seeds": [],
        "baseline_success_seeds": [730072, 730077],
        "terminal_delta_ramp_frames": 20,
        "grasp_and_transport_delta_weight": 0.0,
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
