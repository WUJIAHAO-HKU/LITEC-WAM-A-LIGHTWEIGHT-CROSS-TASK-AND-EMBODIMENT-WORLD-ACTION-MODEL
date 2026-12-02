#!/usr/bin/env python3
"""Probe a route-native PickAndLift regrasp after terminal non-completion."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-after",
        "12",
        "--trajectory-route-alternate-tasks",
        "close_microwave",
        "open_box",
        "pick_and_lift",
        "--trajectory-route-alternate-max-candidates",
        "5",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1070-pick-top5-regrasp-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1070_pick_route_native_regrasp": {
        "development_seed": 730079,
        "initial_train_route_index": 25,
        "terminal_noncompletion_steps": 12,
        "maximum_train_route_candidates": 5,
        "recovery": "observation-ranked train-only route retry",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
