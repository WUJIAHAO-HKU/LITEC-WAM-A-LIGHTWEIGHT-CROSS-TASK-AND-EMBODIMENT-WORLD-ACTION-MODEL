#!/usr/bin/env python3
"""Trust-region scale screen for the rank-0 Plug keypoint candidate."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


SCALE = float(os.environ["PHASE1268_KEYPOINT_SCALE"])
if SCALE not in {0.25, 0.5, 0.75}:
    raise ValueError("PHASE1268_KEYPOINT_SCALE must be 0.25, 0.5, or 0.75")
runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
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
        "--trajectory-route-plug-front-keypoint-scale",
        str(SCALE),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1268-plug-scaled-keypoint-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1268_scaled_keypoint_selection": {
        "episode_indices": [64, 71],
        "parent_candidate": "phase913 composite via phase1100 rank0",
        "full_scale_successes": 2,
        "full_scale_trials": 8,
        "keypoint_checkpoint": CHECKPOINT,
        "keypoint_parameter_count": 178699,
        "maximum_raw_correction_m": 0.015,
        "applied_correction_scale": SCALE,
        "terminal_delta_ramp_frames": 20,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
