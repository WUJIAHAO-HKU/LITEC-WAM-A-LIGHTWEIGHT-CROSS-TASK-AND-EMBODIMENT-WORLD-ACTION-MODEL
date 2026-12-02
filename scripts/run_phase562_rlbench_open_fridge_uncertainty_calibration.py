#!/usr/bin/env python3
"""Uncertainty-gated OpenFridge RGB-D alignment on the fixed dev halves."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


ROOT = runner.ROOT
TASK = "open_fridge"
TRAJECTORY_ROOT = ROOT / "data/rlbench_mt15_rgbd_pilot"
VARIANT = os.environ.get("PHASE562_VARIANT", "baseline")
SPLIT = os.environ.get("PHASE562_SPLIT", "calibration")
VARIANTS = {
    "baseline": (),
    "ood_local10": (
        "--trajectory-route-open-fridge-alignment",
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance", "0.01",
    ),
    "ood_coarse10": (
        "--trajectory-route-open-fridge-alignment",
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance", "0.01",
        "--trajectory-route-open-fridge-front-coarse-alignment",
    ),
    "ood_recovery10": (
        "--trajectory-route-open-fridge-alignment",
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance", "0.01",
        "--trajectory-route-open-fridge-stage-recovery",
    ),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"unsupported Phase562 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase562 split: {SPLIT}")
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
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase562-open-fridge-{VARIANT}-{SPLIT}.v1"
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"phase562_open_fridge_{VARIANT}_v1",
    "trajectory_route_tasks": [TASK],
    "open_fridge_alignment_variant": VARIANT,
    "open_fridge_alignment_min_retrieval_distance": 0.01 if VARIANT != "baseline" else None,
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
