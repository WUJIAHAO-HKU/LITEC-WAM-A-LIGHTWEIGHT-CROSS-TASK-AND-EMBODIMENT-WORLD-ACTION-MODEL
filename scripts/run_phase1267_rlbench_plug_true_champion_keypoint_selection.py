#!/usr/bin/env python3
"""Selection screen for keypoint correction on the exact phase913 Plug parent."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730064, 730072))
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
    "sparseroute-wam.rlbench-phase1267-plug-true-champion-keypoint-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1267_true_champion_keypoint_selection": {
        "episode_indices": [64, 71],
        "parent_candidate": "phase913 exact default Plug route configuration",
        "historical_parent_selection_successes": 0,
        "historical_parent_selection_trials": 8,
        "plug_route_rank": -1,
        "keypoint_checkpoint": CHECKPOINT,
        "keypoint_parameter_count": 178699,
        "maximum_correction_m": 0.015,
        "terminal_delta_ramp_frames": 20,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
