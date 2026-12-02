#!/usr/bin/env python3
"""Screen an opposite-end rigid route transform for PutUmbrella."""

from __future__ import annotations

import run_phase924_rlbench_put_endpoint_reachedroute_seed73 as base


runner = base.runner
parent_policy_command = base.base.base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-grasp-yaw-alignment",
        "--trajectory-route-put-endpoint-opposite-flip",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase925-put-flip-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase925_opposite_endpoint_rigid_transform": {
        "task": base.base.base.base.TASK,
        "seed": 730073,
        "baseline_success": False,
        "opposite_endpoint_threshold_m": 0.08,
        "local_route_rotation_rad": 3.141592653589793,
        "release_pose_compensated": True,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
