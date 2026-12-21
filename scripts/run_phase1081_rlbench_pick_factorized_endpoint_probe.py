#!/usr/bin/env python3
"""Probe object-factorized Pick with safe contact and visible endpoint alignment."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1081-pick-endpoint-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1081_pick_factorized_endpoint": {
        "development_seed": 730079,
        "grasp_route_query": "visible red-object RGB-D geometry only",
        "grasp_height_offset_metres": 0.015,
        "visible_target_maximum_shift_metres": 0.40,
        "endpoint_transition": "demonstrated post-grasp path with interpolated correction",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
