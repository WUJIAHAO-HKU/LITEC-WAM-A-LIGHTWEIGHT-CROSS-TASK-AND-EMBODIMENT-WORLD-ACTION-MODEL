#!/usr/bin/env python3
"""Strict Put calibration combining scene release and route recovery."""

from __future__ import annotations

import run_phase600_rlbench_put_settled_release_gate as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
parent_policy_command = base.policy_command
CHECKPOINT = runner.ROOT / "results/phase671_rlbench_put_observation_progress/selected/route_best.pt"


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-task-checkpoint", f"{TASK}={CHECKPOINT}",
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "74",
        "--trajectory-route-observation-progress-incomplete-threshold", "1.0",
        "--trajectory-route-max-candidates", "3",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase697-put-scene-settled-alternate-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_scene_settled_alternate_recovery": {
        "progress_checkpoint": str(CHECKPOINT),
        "maximum_train_only_candidates": 3,
        "cursor_stall_window": 28,
        "minimum_policy_step": 74,
        "calibration_episode_indices": [72, 75],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
