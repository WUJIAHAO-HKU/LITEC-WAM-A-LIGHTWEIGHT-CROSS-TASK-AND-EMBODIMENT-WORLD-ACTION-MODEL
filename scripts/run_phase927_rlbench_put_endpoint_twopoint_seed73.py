#!/usr/bin/env python3
"""Screen wrist RGB-D two-point registration after opposite-end grasp."""

from __future__ import annotations

import run_phase926_rlbench_put_endpoint_rigid_release_seed73 as base


runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-wrist-carry-servo",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase927-put-twopoint-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase927_wrist_rgbd_two_point_registration": {
        "task": "put_umbrella_in_umbrella_stand",
        "seed": 730073,
        "baseline_success": False,
        "features": ["near_endpoint", "distal_endpoint"],
        "estimated_quantities": ["object_axis", "release_xy", "release_orientation"],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
