#!/usr/bin/env python3
"""Single probe preserving the spatial route target during Slide release."""

from __future__ import annotations

import run_phase1039_rlbench_slide_latched_release_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1040-slide-release-spatial.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1040_slide_release_spatial_target": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "release_latch": "gripper_only_route_spatial_target_preserved",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
