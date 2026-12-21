#!/usr/bin/env python3
"""Route-52 probe with its exact train-only handle-to-gripper geometry."""

from __future__ import annotations

import run_phase1012_rlbench_slide52_closed_pull_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1018-slide52-exact-grasp-geometry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1018_slide52_exact_grasp_geometry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "handle_to_gripper_prior": "selected-train-route-exact-world-offset",
        "side_entry_stages": ["vertical_descent", "in_place_rotation", "lateral_grasp"],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
