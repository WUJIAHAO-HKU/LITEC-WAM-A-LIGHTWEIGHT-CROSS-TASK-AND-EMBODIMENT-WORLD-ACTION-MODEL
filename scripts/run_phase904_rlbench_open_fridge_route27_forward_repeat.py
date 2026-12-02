#!/usr/bin/env python3
"""Repeated fixed-state gate for route-27-only monotonic visual phase."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
ROUTE_INDEX = 27
runner = base.runner
runner.SEEDS = (730075,)
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        TASK,
        "--trajectory-route-observation-progress-forward-only-route-indices",
        str(ROUTE_INDEX),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase904-open-fridge-route27-forward-repeat.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase904_open_fridge_route27_forward_repeat": {
        "task": TASK,
        "optimization_only_route_indices": [ROUTE_INDEX],
        "mechanism": "monotonic learned visual phase",
        "repeated_fixed_state_seed": 730075,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
