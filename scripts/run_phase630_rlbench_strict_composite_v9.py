#!/usr/bin/env python3
"""Full MT15 replay with Slide and route-masked Put reliability bits."""

from __future__ import annotations

import run_phase626_rlbench_strict_composite_v8 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-release-settled-pose-fallback",
        "--trajectory-route-put-release-settled-pose-fallback-route-indices", "28",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase630-strict-composite-v9.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_route_reliability_release": {
        "task": "put_umbrella_in_umbrella_stand",
        "optimization_only_route_indices": [28],
        "selection_decision": (
            "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
        ),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "non_put_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
