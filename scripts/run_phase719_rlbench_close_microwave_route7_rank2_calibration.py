#!/usr/bin/env python3
"""Calibration gate for CloseMicrowave train-route 7 rank-2 sparse fallback."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "close_microwave"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-close-microwave-rank2-initial-route-indices", "12", "7",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase719-close-microwave-route7-rank2-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_route7_rank2_calibration": {
        "task": TASK,
        "top1_optimization_only_route_indices": [12, 7],
        "fallback_rank": 2,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
