#!/usr/bin/env python3
"""Strict calibration gate for bounded ToiletSeatUp RGB-D grasp alignment."""

from __future__ import annotations

import run_phase626_rlbench_strict_composite_v8 as base


TASK = "toilet_seat_up"
RIDGE = (
    base.runner.ROOT
    / "results/phase711_rlbench_toilet_grasp_ridge/toilet_grasp_ridge.npz"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge", str(RIDGE),
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.05",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase712-toilet-grasp-ridge-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "toilet_grasp_ridge": {
        "artifact": str(RIDGE),
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "maximum_xy_shift_m": 0.05,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
