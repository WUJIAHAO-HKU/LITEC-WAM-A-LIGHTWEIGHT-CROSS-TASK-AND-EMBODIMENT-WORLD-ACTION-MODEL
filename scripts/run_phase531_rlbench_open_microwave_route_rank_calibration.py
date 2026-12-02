#!/usr/bin/env python3
"""Strict train-only route-rank calibration for RLBench open_microwave.

Only development-calibration episodes 72--75 are used here.  Rank zero is the
Phase510 baseline; this runner evaluates alternate ranks without accessing the
held-out development episodes (76--79), official validation, or sealed test.
"""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "open_microwave"
ROUTE_RANK = int(os.environ.get("PHASE531_ROUTE_RANK", "1"))
if ROUTE_RANK not in {1, 2, 3}:
    raise ValueError(f"unsupported Phase531 route rank: {ROUTE_RANK}")
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", TASK,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-rank", str(ROUTE_RANK),
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase531-open-microwave-rank{ROUTE_RANK}-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"open_microwave_rank{ROUTE_RANK}_calibration_v1",
    "trajectory_route_tasks": [TASK],
    "trajectory_route_rank": ROUTE_RANK,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
