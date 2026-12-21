#!/usr/bin/env python3
"""Contemporaneous rank-control gate for PlugCharger sparse routing."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "plug_charger_in_power_supply"
RANK = int(os.environ.get("PHASE553_RANK", "0"))
SPLIT = os.environ.get("PHASE553_SPLIT", "calibration")
if RANK not in {0, 1, 2, 3}:
    raise ValueError(f"unsupported Phase553 rank: {RANK}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase553 split: {SPLIT}")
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
    ]
    if RANK > 0:
        command += ["--trajectory-route-plug-route-rank", str(RANK)]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = (
    tuple(range(730072, 730076))
    if SPLIT == "calibration"
    else tuple(range(730076, 730080))
)
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase553-plug-rank{RANK}-{SPLIT}.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"phase553_rank{RANK}_control_v1",
    "trajectory_route_tasks": [TASK],
    "plug_route_rank": RANK,
    "contemporaneous_rank0_control": True,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": SPLIT == "heldout",
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
