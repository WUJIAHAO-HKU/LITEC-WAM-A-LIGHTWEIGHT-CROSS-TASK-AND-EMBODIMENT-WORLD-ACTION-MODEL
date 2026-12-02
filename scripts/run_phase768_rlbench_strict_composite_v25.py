#!/usr/bin/env python3
"""Full MT15 replay with the accepted exact OpenFridge overlay."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
CHECKPOINT = (
    base.runner.ROOT
    / "results/phase641_rlbench_open_fridge_observation_progress/selected/route_best.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint", str(CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-anchor-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "75",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase768-strict-composite-v25.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase768_exact_open_fridge_overlay": {
        "decision": "results/phase767_rlbench_open_fridge_exact_overlay_selection/decision.json",
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
