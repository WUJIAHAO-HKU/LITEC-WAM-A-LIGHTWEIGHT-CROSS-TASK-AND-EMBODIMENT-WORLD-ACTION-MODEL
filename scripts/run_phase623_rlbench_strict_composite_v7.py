#!/usr/bin/env python3
"""Full MT15 dev replay with accepted post-release Slide hysteresis."""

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


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase623-strict-composite-v7.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_postrelease_progress_hysteresis": {
        "task": TASK,
        "semantic_gate": "executed_close_then_open_gripper_history",
        "selection_decision": (
            "results/phase621_rlbench_slide_postrelease_progress_calibration/decision.json"
        ),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "non_slide_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
