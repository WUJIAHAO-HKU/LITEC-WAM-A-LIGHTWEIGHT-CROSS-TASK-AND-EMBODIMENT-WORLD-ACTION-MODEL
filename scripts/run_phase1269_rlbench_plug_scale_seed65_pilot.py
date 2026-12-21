#!/usr/bin/env python3
"""Single selection-seed threshold pilot for Plug keypoint trust scaling."""

from __future__ import annotations

import os


os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


SCALE = float(os.environ["PHASE1269_KEYPOINT_SCALE"])
if SCALE not in {0.5, 0.75}:
    raise ValueError("PHASE1269_KEYPOINT_SCALE must be 0.5 or 0.75")
runner = base.runner
runner.SEEDS = (730065,)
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1269-plug-scale-seed65-pilot.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1269_scale_seed65_pilot": {
        "selection_episode_index": 65,
        "applied_correction_scale": SCALE,
        "maximum_raw_correction_m": 0.015,
        "used_for_parameter_selection": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
