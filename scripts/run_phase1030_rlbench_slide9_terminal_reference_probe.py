#!/usr/bin/env python3
"""Episode9 probe with terminal train-reference handle association."""

from __future__ import annotations

import run_phase1029_rlbench_slide9_early_temporal_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1030-slide9-terminal-reference.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1030_slide9_terminal_reference": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "terminal_pose_gate_m": 0.020,
        "candidate_association": "translated_train_reference_nearest",
        "grasp_geometry": "selected_train_route_exact",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
