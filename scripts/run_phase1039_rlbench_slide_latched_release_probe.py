#!/usr/bin/env python3
"""Single fixed-state probe of non-stalling latched Slide release."""

from __future__ import annotations

import run_phase1038_rlbench_slide_gated_se2_fixed8 as base


runner = base.runner
runner.SEEDS = (730079,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1039-slide-latched-release.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1039_slide_latched_release": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "release_latch": "gripper_only_spatial_target_preserved",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
