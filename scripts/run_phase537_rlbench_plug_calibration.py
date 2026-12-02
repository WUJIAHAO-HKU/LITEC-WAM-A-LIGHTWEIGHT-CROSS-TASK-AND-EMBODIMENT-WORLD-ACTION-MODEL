#!/usr/bin/env python3
"""Strict train-only sparse-route calibration for plug_charger."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "plug_charger_in_power_supply"
VARIANT = os.environ.get("PHASE537_VARIANT", "rank1")
if VARIANT not in {"rank1", "rank2", "insertion_search"}:
    raise ValueError(f"unsupported Phase537 variant: {VARIANT}")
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
    if VARIANT in {"rank1", "rank2"}:
        command += ["--trajectory-route-plug-route-rank", VARIANT[-1]]
    else:
        command += ["--trajectory-route-plug-insertion-search"]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase537-plug-{VARIANT}-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"plug_{VARIANT}_calibration_v1",
    "trajectory_route_tasks": [TASK],
    "plug_route_rank": int(VARIANT[-1]) if VARIANT.startswith("rank") else 0,
    "observation_driven_insertion_search": VARIANT == "insertion_search",
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
