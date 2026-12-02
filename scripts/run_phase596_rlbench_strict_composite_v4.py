#!/usr/bin/env python3
"""Full MT15 dev replay with accepted Slide and OpenMicrowave recovery."""

from __future__ import annotations

import run_phase591_rlbench_strict_composite_v3 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-microwave-original-route-retry",
        "--trajectory-route-open-microwave-outcome-diagnostics",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase596-strict-composite-v4.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_microwave_original_route_retry": {
        "maximum_replays": 1,
        "calibration_successes": 3,
        "calibration_trials": 4,
        "heldout_successes": 4,
        "heldout_trials": 4,
        "selection_decision": (
            "results/phase594_rlbench_open_microwave_retry_calibration/decision.json"
        ),
    },
    "non_open_microwave_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
