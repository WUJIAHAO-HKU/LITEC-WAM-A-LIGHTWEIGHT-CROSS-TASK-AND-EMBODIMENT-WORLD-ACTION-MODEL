#!/usr/bin/env python3
"""Probe SE(2) Slide alignment with its bounded 25 mm vertical refinement."""

from __future__ import annotations

import run_phase1036_rlbench_slide9_se2_terminal_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1037-slide9-se2-z25.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1037_slide9_se2_z25": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "maximum_terminal_z_correction_m": 0.025,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
