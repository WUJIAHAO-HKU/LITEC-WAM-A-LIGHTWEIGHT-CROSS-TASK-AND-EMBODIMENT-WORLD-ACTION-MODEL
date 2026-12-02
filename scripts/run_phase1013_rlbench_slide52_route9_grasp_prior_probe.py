#!/usr/bin/env python3
"""Route-52 probe using the accepted route-9 handle-to-gripper prior."""

from __future__ import annotations

import run_phase1012_rlbench_slide52_closed_pull_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-broad-handle-route-indices", "9", "52",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1013-slide52-route9-grasp-prior.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1013_slide52_route9_grasp_prior": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "handle_to_gripper_prior": "accepted-route9-reference-index9",
        "broad_handle_route_indices": [9, 52],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
