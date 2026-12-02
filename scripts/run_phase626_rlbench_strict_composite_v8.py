#!/usr/bin/env python3
"""Full MT15 dev replay with accepted route-masked Slide hysteresis."""

from __future__ import annotations

import run_phase596_rlbench_strict_composite_v4 as base


TASK = "slide_cabinet_open"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks", TASK,
        "--trajectory-route-observation-progress-forward-only-route-indices", "20",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase626-strict-composite-v8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_route_reliability_hysteresis": {
        "task": TASK,
        "optimization_only_route_indices": [20],
        "selection_decision": (
            "results/phase624_rlbench_slide_route20_progress_calibration/decision.json"
        ),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "non_slide_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
