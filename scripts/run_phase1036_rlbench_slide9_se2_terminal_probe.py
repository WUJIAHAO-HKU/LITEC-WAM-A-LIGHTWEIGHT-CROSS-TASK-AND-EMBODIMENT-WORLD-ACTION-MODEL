#!/usr/bin/env python3
"""Probe SE(2)-consistent terminal handle refinement on failed Slide state."""

from __future__ import annotations

import run_phase1035_rlbench_slide9_rgbd_se2_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1036-slide9-se2-terminal.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1036_slide9_se2_terminal": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "alignment_distance_frame": "transformed_route_frame",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
