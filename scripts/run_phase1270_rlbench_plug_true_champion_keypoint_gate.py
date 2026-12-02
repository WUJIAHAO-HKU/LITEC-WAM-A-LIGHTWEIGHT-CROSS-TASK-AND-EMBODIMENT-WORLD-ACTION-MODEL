#!/usr/bin/env python3
"""Complete gate for the selected keypoint correction on exact phase913 parent."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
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
        "--trajectory-route-plug-front-keypoint-scale",
        "1.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1270-plug-keypoint-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1270_true_champion_keypoint_gate": {
        "selection_episode_indices": [64, 71],
        "selection_successes": 1,
        "selection_trials": 8,
        "historical_parent_selection_successes": 0,
        "closed_loop_gate_episode_indices": [72, 79],
        "parent_candidate": "phase913 exact default Plug route configuration",
        "plug_route_rank": -1,
        "keypoint_checkpoint": CHECKPOINT,
        "keypoint_parameter_count": 178699,
        "maximum_raw_correction_m": 0.015,
        "applied_correction_scale": 1.0,
        "terminal_delta_ramp_frames": 20,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
