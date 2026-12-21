#!/usr/bin/env python3
"""Full MT15 dev replay with the strictly accepted Slide RGB-D alignment."""

from __future__ import annotations

import run_phase546_rlbench_strict_composite_gate_v2 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-observed-pull-completion",
        "--trajectory-route-slide-outcome-diagnostics",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase591-strict-composite-v3.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_rgbd_alignment": {
        "variant": "reference",
        "max_shift_m": 0.035,
        "calibration_successes": 1,
        "calibration_trials": 4,
        "heldout_successes": 3,
        "heldout_trials": 4,
        "selection_decision": (
            "results/phase589_rlbench_slide_rgbd_selection/decision.json"
        ),
    },
    "slide_observed_pull_completion": True,
    "non_slide_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
