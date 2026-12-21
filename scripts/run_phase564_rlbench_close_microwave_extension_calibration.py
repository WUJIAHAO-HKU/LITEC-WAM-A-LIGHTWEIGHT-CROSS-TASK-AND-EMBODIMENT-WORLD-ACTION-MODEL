#!/usr/bin/env python3
"""Train-route terminal-extension gate for RLBench close_microwave."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


ROOT = runner.ROOT
TASK = "close_microwave"
TRAJECTORY_ROOT = ROOT / "data/rlbench_mt15_rgbd_pilot"
VARIANT = os.environ.get("PHASE564_VARIANT", "baseline")
SPLIT = os.environ.get("PHASE564_SPLIT", "calibration")
EXTENSIONS = {
    "baseline": 0.0,
    "extend10": 0.010,
    "extend20": 0.020,
    "extend30": 0.030,
}
if VARIANT not in EXTENSIONS:
    raise ValueError(f"unsupported Phase564 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase564 split: {SPLIT}")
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
    if EXTENSIONS[VARIANT] > 0.0:
        command += [
            "--trajectory-route-terminal-extension",
            str(EXTENSIONS[VARIANT]),
        ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = (
    tuple(range(730072, 730076))
    if SPLIT == "calibration"
    else tuple(range(730076, 730080))
)
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase564-close-microwave-{VARIANT}-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_tasks": [TASK],
    "terminal_extension_m": EXTENSIONS[VARIANT],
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
