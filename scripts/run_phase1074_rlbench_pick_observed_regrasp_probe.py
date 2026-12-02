#!/usr/bin/env python3
"""Probe live RGB-D PickAndLift regrasp with a bounded contact cross."""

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
        "6",
        "--trajectory-route-pick-observed-regrasp",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1074-pick-observed-regrasp-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1074_pick_observed_regrasp": {
        "development_seed": 730079,
        "initial_route": "unchanged champion object-geometry route",
        "failure_signal": "terminal non-completion for 12 observed actions",
        "recovery": "fresh front RGB-D centre plus bounded 8mm XY cross",
        "maximum_total_route_attempts": 6,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
