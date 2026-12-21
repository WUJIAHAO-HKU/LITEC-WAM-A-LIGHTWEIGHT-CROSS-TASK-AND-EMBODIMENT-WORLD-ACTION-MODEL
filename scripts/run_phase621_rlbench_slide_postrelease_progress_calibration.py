#!/usr/bin/env python3
"""Slide calibration gate for post-release-only monotonic visual progress."""

from __future__ import annotations

import run_phase596_rlbench_strict_composite_v4 as base


TASK = "slide_cabinet_open"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-postrelease-forward-only-tasks",
        TASK,
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase621-slide-postrelease-progress-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_postrelease_progress_hysteresis": {
        "task": TASK,
        "semantic_gate": "executed_close_then_open_gripper_history",
        "pre_release_visual_rewind_retained": True,
        "post_release_visual_rewind_disabled": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
