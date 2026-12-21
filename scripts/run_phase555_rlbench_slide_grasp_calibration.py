#!/usr/bin/env python3
"""Strict slide-grasp variants with the train-only observation-progress route."""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


ROOT = runner.ROOT
TASK = "slide_cabinet_open"
TRAJECTORY_ROOT = ROOT / "data/rlbench_mt15_rgbd_pilot"
PROGRESS_CHECKPOINT = (
    ROOT
    / "results/phase512_rlbench_trainonly_weak5_observation_progress"
    / "seed_20260910/route_best.pt"
)
VARIANT = os.environ.get("PHASE555_VARIANT", "baseline")
SPLIT = os.environ.get("PHASE555_SPLIT", "calibration")
VARIANTS = {
    "baseline": (),
    "handle_strict": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
    ),
    "handle_wide_preclose": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
    ),
    "handle_observed_pull": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-observed-pull-completion",
    ),
    "wide_observed_pull": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-observed-pull-completion",
    ),
    "wide_extend20": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-pull-extension", "0.020",
    ),
    "wide_observed_extend20": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-observed-pull-completion",
        "--trajectory-route-slide-pull-extension", "0.020",
    ),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"unsupported Phase555 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase555 split: {SPLIT}")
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
        "--trajectory-route-observation-progress-checkpoint", str(PROGRESS_CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-anchor",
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
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase555-slide-{VARIANT}-{SPLIT}.v1"
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": f"phase555_{VARIANT}_v1",
    "trajectory_route_tasks": [TASK],
    "observation_progress_tasks": [TASK],
    "observation_progress_train_episode_indices": [0, 63],
    "observation_progress_selection_episode_indices": [64, 71],
    "variant": VARIANT,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": SPLIT == "heldout",
    "contemporaneous_baseline": True,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
