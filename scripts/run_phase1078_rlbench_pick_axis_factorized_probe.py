#!/usr/bin/env python3
"""Probe Pick routing by object position plus observable tabletop orientation."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-pick-object-only-route",
        "--trajectory-route-pick-object-axis-weight",
        "0.08",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1078-pick-axis-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1078_pick_axis_route": {
        "development_seed": 730079,
        "route_geometry": "front RGB-D object centre plus undirected major axis",
        "axis_weight_metres_per_radian": 0.08,
        "goal_endpoint_alignment": "separate visible success-target RGB-D geometry",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
