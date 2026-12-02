#!/usr/bin/env python3
"""Route-52 coupled side-entry probe with exact route grasp geometry."""

from __future__ import annotations

import run_phase1018_rlbench_slide52_exact_grasp_geometry_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1019-slide52-coupled-exact-grasp.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1019_slide52_coupled_exact_grasp": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "side_entry": "coupled-descent-and-rotation",
        "handle_to_gripper_prior": "selected-train-route-exact-world-offset",
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
