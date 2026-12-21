#!/usr/bin/env python3
"""Full MT15 replay with task-isolated Slide, ToiletUp, and OpenFridge progress heads."""

from __future__ import annotations

import json

import run_phase636_rlbench_strict_composite_v11 as base


ROOT = base.runner.ROOT
SLIDE = "slide_cabinet_open"
TOILET = "toilet_seat_up"
FRIDGE = "open_fridge"
TOILET_CHECKPOINT = (
    ROOT
    / "results/phase637_rlbench_toilet_up_observation_progress/selected/route_best.pt"
)
FRIDGE_CHECKPOINT = (
    ROOT
    / "results/phase641_rlbench_open_fridge_observation_progress/selected/route_best.pt"
)
TOILET_ACCEPTED = json.loads(
    (
        ROOT
        / "results/phase638_rlbench_toilet_up_progress_recovery_calibration/decision.json"
    ).read_text()
).get("accepted", False)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        # The inherited Slide head remains the global default, but anchoring is
        # explicitly isolated to Slide so new embodiments cannot change it.
        "--trajectory-route-observation-progress-anchor-tasks", SLIDE,
        "--trajectory-route-observation-progress-task-checkpoint",
        f"{FRIDGE}={FRIDGE_CHECKPOINT}",
    ]
    recovery_tasks = [FRIDGE]
    if TOILET_ACCEPTED:
        command += [
            "--trajectory-route-observation-progress-task-checkpoint",
            f"{TOILET}={TOILET_CHECKPOINT}",
        ]
        recovery_tasks.insert(0, TOILET)
    command += [
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        *recovery_tasks,
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "74",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
        "--trajectory-route-max-candidates", "3",
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase644-strict-composite-v13.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "task_isolated_progress_router": {
        "global_anchor_tasks": [SLIDE],
        "cursor_stall_recovery_tasks": (
            [TOILET, FRIDGE] if TOILET_ACCEPTED else [FRIDGE]
        ),
        "toilet_checkpoint": (
            str(TOILET_CHECKPOINT) if TOILET_ACCEPTED else None
        ),
        "open_fridge_checkpoint": str(FRIDGE_CHECKPOINT),
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
