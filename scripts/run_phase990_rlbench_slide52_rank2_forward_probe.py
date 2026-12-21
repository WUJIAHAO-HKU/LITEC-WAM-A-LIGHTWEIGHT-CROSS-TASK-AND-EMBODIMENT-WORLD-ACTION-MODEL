#!/usr/bin/env python3
"""Single fixed-state probe of rank-2 Slide route with forward-only anchoring."""

from __future__ import annotations

import run_phase989_rlbench_slide52_rank2_probe as base


TASK = base.TASK
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        TASK,
        "--trajectory-route-observation-progress-forward-only-route-indices",
        "20",
        "56",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase990-slide52-rank2-forward-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase990_slide_rank2_forward_only_probe": {
        "task": TASK,
        "seed": 730079,
        "retrieval_rank": 2,
        "selected_train_route": 56,
        "forward_only_route_indices": [20, 56],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
