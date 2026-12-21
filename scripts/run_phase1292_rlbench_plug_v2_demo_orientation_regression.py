#!/usr/bin/env python3
"""Known-success regression gate for v2 XYZ plus demo-aligned orientation."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


runner = base.runner
runner.SEEDS = (730065, 730066)
parent_policy_command = runner.policy_command
CHECKPOINT = (
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1291_rlbench_plug_v2_demo_orientation/plug_v2_demo_orientation.pt"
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
    "sparseroute-wam.rlbench-phase1292-plug-v2-demo-orientation-regression.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1292_known_success_regression_gate": {
        "episode_indices": [65, 66],
        "baseline_successes": 2,
        "baseline_trials": 2,
        "checkpoint": CHECKPOINT,
        "neural_parameter_count": 178699,
        "orientation_calibration_parameters": 118,
        "train_only_orientation_mean_deg": 0.195293,
        "train_only_orientation_p90_deg": 0.446453,
        "position_output_unchanged_from_phase1260": True,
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
