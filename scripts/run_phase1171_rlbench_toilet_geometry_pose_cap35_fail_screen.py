#!/usr/bin/env python3
"""Screen selection-supported 35 mm geometry cap with quaternion residual."""

from __future__ import annotations

import run_phase1145_rlbench_toilet_up_fixed_gate_baseline as base


runner = base.runner
runner.SEEDS = (730079,)
RIDGE = runner.ROOT / "results/phase1170_rlbench_toilet_geometry_pose_ridge/toilet_geometry_pose_ridge.npz"
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge", str(RIDGE),
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.035",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1171-toilet-geometry-pose-cap35-fail-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1171_geometry_pose_cap35_fail_screen": {
        "artifact": str(RIDGE),
        "fixed_state_episode_index": 79,
        "position_cap_m": 0.035,
        "orientation_blend": 0.25,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
