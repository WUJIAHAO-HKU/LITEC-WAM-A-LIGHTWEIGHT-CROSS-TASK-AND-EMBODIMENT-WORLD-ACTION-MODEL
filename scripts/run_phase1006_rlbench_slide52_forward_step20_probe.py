#!/usr/bin/env python3
"""Fixed-state route-52 forward-only probe with a 20 mm planner step."""

from __future__ import annotations

import run_phase1005_rlbench_slide52_forward_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-step",
        "0.020",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1006-slide52-forward-step20.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1006_slide52_forward_step20": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 0, "selected_train_route": 52,
        "max_step_m": 0.020, "forward_only_route_indices": [20, 52],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
