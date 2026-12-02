#!/usr/bin/env python3
"""Strict fixed-state gate for factorized Pick grasp and visible endpoint alignment."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-pick-object-only-route",
        "--trajectory-route-pick-grasp-height-offset",
        "0.015",
        "--trajectory-route-pick-final-alignment-max-shift",
        "0.40",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1082-pick-gate8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1082_pick_factorized_endpoint_gate": {
        "parent_pick_successes": 7,
        "parent_pick_trials": 8,
        "required_candidate_successes": 8,
        "required_lost_parent_success_seeds": [],
        "grasp_route_query": "visible red-object RGB-D geometry only",
        "grasp_height_offset_metres": 0.015,
        "visible_target_maximum_shift_metres": 0.40,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
