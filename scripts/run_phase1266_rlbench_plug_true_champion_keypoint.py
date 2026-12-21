#!/usr/bin/env python3
"""Terminal keypoint correction on the exact accepted phase913 Plug parent."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = (730072, 730077)
parent_policy_command = base.policy_command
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
    "sparseroute-wam.rlbench-phase1266-plug-true-champion-keypoint.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1266_true_champion_keypoint": {
        "episode_indices": [72, 77],
        "parent_candidate": "phase913 exact default Plug route configuration",
        "plug_route_rank": -1,
        "keypoint_checkpoint": CHECKPOINT,
        "keypoint_parameter_count": 178699,
        "maximum_correction_m": 0.015,
        "terminal_delta_ramp_frames": 20,
        "parallel_rollouts": 1,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
