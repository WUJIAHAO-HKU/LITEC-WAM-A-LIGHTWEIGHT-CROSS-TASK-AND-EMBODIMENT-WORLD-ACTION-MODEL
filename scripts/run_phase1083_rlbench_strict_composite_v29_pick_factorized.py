#!/usr/bin/env python3
"""Full MT15 regression: Phase913 champion plus accepted Pick gate8."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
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
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1083-strict-composite-v29-pick-factorized.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_pick_factorized_endpoint_v29": {
        "parent_champion": (
            "results/phase913_rlbench_strict_composite_v28_put_sparse_body/summary.json"
        ),
        "parent_total_successes": 97,
        "parent_pick_successes": 7,
        "candidate_pick_successes": 8,
        "pick_trials": 8,
        "new_success_seeds": [730079],
        "lost_success_seeds": [],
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
