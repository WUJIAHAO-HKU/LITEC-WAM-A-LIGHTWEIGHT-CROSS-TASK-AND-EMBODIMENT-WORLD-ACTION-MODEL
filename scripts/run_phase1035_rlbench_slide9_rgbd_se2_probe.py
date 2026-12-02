#!/usr/bin/env python3
"""Probe front-RGB-D SE(2) cabinet alignment on the failed Slide state."""

from __future__ import annotations

import run_phase1034_rlbench_slide9_observed_release_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-scene-yaw-route-indices",
        "9",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1035-slide9-rgbd-se2.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1035_slide9_rgbd_se2": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "scene_transform": "front_rgbd_brown_cabinet_se2",
        "position_and_orientation_transformed": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
