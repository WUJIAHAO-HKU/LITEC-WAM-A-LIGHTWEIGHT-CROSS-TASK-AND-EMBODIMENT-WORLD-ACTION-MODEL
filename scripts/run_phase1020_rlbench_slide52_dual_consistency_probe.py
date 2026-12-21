#!/usr/bin/env python3
"""Route-52 probe with dual-consistency handle candidate selection."""

from __future__ import annotations

import run_phase1019_rlbench_slide52_coupled_exact_grasp_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1020-slide52-dual-consistency.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1020_slide52_dual_consistency": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "handle_candidate_score": "train-center-distance+0.5*wrist-distance",
        "handle_to_gripper_prior": "selected-train-route-exact-world-offset",
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
