#!/usr/bin/env python3
"""Strict train-only route-rank gate for RLBench toilet_seat_up."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


ROOT = runner.ROOT
TASK = "toilet_seat_up"
TRAJECTORY_ROOT = ROOT / "data/rlbench_mt15_rgbd_pilot"
VARIANT = os.environ.get("PHASE560_VARIANT", "rank0")
SPLIT = os.environ.get("PHASE560_SPLIT", "calibration")
RANKS = {"rank0": 0, "rank1": 1, "rank2": 2, "rank3": 3}
if VARIANT not in RANKS:
    raise ValueError(f"unsupported Phase560 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase560 split: {SPLIT}")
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
        "--trajectory-route-rank", str(RANKS[VARIANT]),
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = (
    tuple(range(730072, 730076))
    if SPLIT == "calibration"
    else tuple(range(730076, 730080))
)
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase560-toilet-up-{VARIANT}-{SPLIT}.v1"
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"phase560_toilet_up_{VARIANT}_v1",
    "trajectory_route_tasks": [TASK],
    "trajectory_route_rank": RANKS[VARIANT],
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": SPLIT == "heldout",
    "contemporaneous_baseline": True,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
