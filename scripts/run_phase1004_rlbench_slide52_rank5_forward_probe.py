#!/usr/bin/env python3
"""Fixed-state rank-5 Slide probe with route-1 forward-only anchoring."""

from __future__ import annotations

import run_phase1002_rlbench_slide52_rank5_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "--trajectory-route-observation-progress-forward-only-route-indices",
        "1",
        "20",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1004-slide52-rank5-forward.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1004_slide52_rank5_forward": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 5, "selected_train_route": 1,
        "forward_only_route_indices": [1, 20],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
