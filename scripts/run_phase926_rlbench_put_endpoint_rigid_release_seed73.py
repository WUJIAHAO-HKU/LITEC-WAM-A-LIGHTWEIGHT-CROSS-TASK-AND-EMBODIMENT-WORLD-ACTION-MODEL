#!/usr/bin/env python3
"""Screen a fully rigid opposite-end route through the release pose."""

from __future__ import annotations

import run_phase925_rlbench_put_endpoint_flip_seed73 as base


runner = base.runner
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase926-put-rigid-release-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase926_opposite_endpoint_rigid_release": {
        "task": "put_umbrella_in_umbrella_stand",
        "seed": 730073,
        "baseline_success": False,
        "opposite_endpoint_threshold_m": 0.08,
        "local_route_rotation_rad": 3.141592653589793,
        "release_transform": "same_rigid_transform_as_grasp_and_carry",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
