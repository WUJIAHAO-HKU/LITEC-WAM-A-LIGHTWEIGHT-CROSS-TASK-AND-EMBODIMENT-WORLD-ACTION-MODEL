#!/usr/bin/env python3
"""Route-52 RGB-D aligned probe with post-grasp monotonic pulling."""

from __future__ import annotations

import run_phase1011_rlbench_slide52_rgbd_rigid_align_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1012-slide52-closed-pull.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1012_slide52_closed_pull": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "pregrasp_progress": "physical-pose-gated",
        "postgrasp_progress": "monotonic-single-frame",
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
