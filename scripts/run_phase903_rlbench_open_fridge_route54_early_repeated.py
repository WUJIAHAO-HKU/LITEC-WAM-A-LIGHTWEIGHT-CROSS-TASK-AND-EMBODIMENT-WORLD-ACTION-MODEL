#!/usr/bin/env python3
"""Repeated two-state gate for earlier route-54 visual-stall recovery."""

from __future__ import annotations

import run_phase902_rlbench_open_fridge_route54_progress_only as base


TASK = "open_fridge"
runner = base.runner
runner.SEEDS = (730072, 730079)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    inherited = f"{TASK}=250"
    replacement = f"{TASK}=200"
    if command.count(inherited) != 1:
        raise RuntimeError(
            "expected exactly one inherited OpenFridge stall threshold"
        )
    return [replacement if item == inherited else item for item in command]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase903-open-fridge-route54-early-repeated.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase903_open_fridge_route54_early_repeated": {
        "task": TASK,
        "optimization_only_route_indices": [54],
        "minimum_policy_step": 200,
        "minimum_step_source": "route54 optimization length=182 plus 18-step margin",
        "repeated_fixed_state_seeds": [730072, 730079],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
