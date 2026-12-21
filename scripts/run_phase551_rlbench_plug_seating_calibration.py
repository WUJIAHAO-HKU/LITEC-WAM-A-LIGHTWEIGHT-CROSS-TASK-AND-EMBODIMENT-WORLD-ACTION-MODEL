#!/usr/bin/env python3
"""Train-only PlugCharger seating variants on fixed development splits."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "plug_charger_in_power_supply"
VARIANT = os.environ.get("PHASE551_VARIANT", "extension2_dwell8")
SPLIT = os.environ.get("PHASE551_SPLIT", "calibration")
VARIANTS = {
    "extension2_dwell8": (
        "--trajectory-route-plug-terminal-extension", "0.002",
        "--trajectory-route-plug-insertion-dwell-steps", "8",
    ),
    "extension4_dwell8": (
        "--trajectory-route-plug-terminal-extension", "0.004",
        "--trajectory-route-plug-insertion-dwell-steps", "8",
    ),
    "wiggle1_dwell12": (
        "--trajectory-route-plug-insertion-dwell-steps", "12",
        "--trajectory-route-plug-insertion-wiggle", "0.001",
        "--trajectory-route-plug-insertion-wiggle-2d",
    ),
    "extension2_wiggle1_dwell12": (
        "--trajectory-route-plug-terminal-extension", "0.002",
        "--trajectory-route-plug-insertion-dwell-steps", "12",
        "--trajectory-route-plug-insertion-wiggle", "0.001",
        "--trajectory-route-plug-insertion-wiggle-2d",
    ),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"unsupported Phase551 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase551 split: {SPLIT}")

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
        *VARIANTS[VARIANT],
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = (
    tuple(range(730072, 730076))
    if SPLIT == "calibration"
    else tuple(range(730076, 730080))
)
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase551-plug-{VARIANT}-{SPLIT}.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"phase551_{VARIANT}_v1",
    "trajectory_route_tasks": [TASK],
    "variant": VARIANT,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": SPLIT == "heldout",
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
