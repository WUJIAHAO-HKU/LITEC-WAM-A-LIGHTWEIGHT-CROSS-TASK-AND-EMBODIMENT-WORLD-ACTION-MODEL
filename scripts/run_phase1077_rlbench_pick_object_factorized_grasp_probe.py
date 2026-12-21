#!/usr/bin/env python3
"""Probe object-only Pick routing with route-conditioned grasp alignment."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-pick-object-only-route",
        "--trajectory-route-pick-route-grasp-alignment",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1077-pick-object-factorized-grasp-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1077_pick_object_factorized_grasp": {
        "development_seed": 730079,
        "grasp_route_query": "visible red-object RGB-D geometry only",
        "grasp_contact": "selected-route RGB-D demonstrated contact offset",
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
