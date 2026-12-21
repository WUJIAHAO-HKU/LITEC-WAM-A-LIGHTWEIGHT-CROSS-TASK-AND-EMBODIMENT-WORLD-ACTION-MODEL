#!/usr/bin/env python3
"""Fixed-state rank-4 Slide probe with route-45 forward-only anchoring."""

from __future__ import annotations

import run_phase1001_rlbench_slide52_rank4_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "--trajectory-route-observation-progress-forward-only-route-indices",
        "20",
        "45",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1003-slide52-rank4-forward.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1003_slide52_rank4_forward": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 4, "selected_train_route": 45,
        "forward_only_route_indices": [20, 45],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
