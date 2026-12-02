#!/usr/bin/env python3
"""MT15 replay with accepted OpenFridge and CloseFridge progress heads."""

from __future__ import annotations

import run_phase665_rlbench_strict_composite_v13_anchorfix as base


CLOSE_FRIDGE = "close_fridge"
OPEN_FRIDGE = "open_fridge"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase669_rlbench_close_fridge_observation_progress/selected/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-task-checkpoint",
        f"{CLOSE_FRIDGE}={CHECKPOINT}",
        "--trajectory-route-observation-progress-tasks", CLOSE_FRIDGE, OPEN_FRIDGE,
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        CLOSE_FRIDGE, OPEN_FRIDGE,
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase668-strict-composite-v19.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_fridge_progress_route_recovery": {
        "selection_decision": "results/phase666_rlbench_close_fridge_progress_recovery_selection/decision.json",
        "checkpoint": str(CHECKPOINT),
        "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 74,
        "cursor_stall_window": 28,
        "incomplete_progress_threshold": 0.98,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
