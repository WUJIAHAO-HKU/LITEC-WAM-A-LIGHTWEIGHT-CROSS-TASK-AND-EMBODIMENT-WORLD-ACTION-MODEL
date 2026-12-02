#!/usr/bin/env python3
"""Strict train-only RGB-D grasp calibration for take_umbrella."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "take_umbrella_out_of_umbrella_stand"
VARIANT = os.environ.get("PHASE535_VARIANT", "grasp")
if VARIANT not in {"grasp", "grasp_retry", "rank1_grasp"}:
    raise ValueError(f"unsupported Phase535 variant: {VARIANT}")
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
        "--trajectory-route-umbrella-grasp-alignment",
    ]
    if VARIANT == "grasp_retry":
        command += ["--trajectory-route-umbrella-attachment-retry"]
    elif VARIANT == "rank1_grasp":
        command += ["--trajectory-route-rank", "1"]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase535-take-umbrella-{VARIANT}-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"take_umbrella_{VARIANT}_calibration_v1",
    "trajectory_route_tasks": [TASK],
    "ordinary_front_rgbd_grasp_alignment": True,
    "attachment_retry": VARIANT == "grasp_retry",
    "trajectory_route_rank": 1 if VARIANT == "rank1_grasp" else 0,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
