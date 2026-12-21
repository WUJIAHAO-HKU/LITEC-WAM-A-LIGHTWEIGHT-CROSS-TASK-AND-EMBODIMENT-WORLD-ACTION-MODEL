#!/usr/bin/env python3
"""Calibration for PutUmbrella learned-progress alternate-route recovery."""

from __future__ import annotations

import run_phase665_rlbench_strict_composite_v13_anchorfix as base


TASK = "put_umbrella_in_umbrella_stand"
SLIDE = "slide_cabinet_open"
OPEN_FRIDGE = "open_fridge"
CHECKPOINT = base.runner.ROOT / "results/phase671_rlbench_put_observation_progress/selected/route_best.pt"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-task-checkpoint", f"{TASK}={CHECKPOINT}",
        # Keep the inherited global Slide progress head active. PutUmbrella
        # and OpenFridge are supplied by task-isolated v4 checkpoints.
        "--trajectory-route-observation-progress-tasks", SLIDE, TASK, OPEN_FRIDGE,
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        TASK, OPEN_FRIDGE,
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase674-put-progress-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_progress_route_recovery": {
        "checkpoint": str(CHECKPOINT), "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 74, "cursor_stall_window": 28,
        "incomplete_progress_threshold": 0.98,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False, "shared_body_frozen": True,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
