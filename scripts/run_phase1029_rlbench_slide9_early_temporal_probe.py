#!/usr/bin/env python3
"""Episode9 probe with early temporal-static handle alignment."""

from __future__ import annotations

import run_phase1028_rlbench_slide9_temporal_static_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1029-slide9-early-temporal.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1029_slide9_early_temporal": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "alignment_lead_frames": 24,
        "grasp_geometry": "selected_train_route_exact",
        "candidate_gate": "world-static-over-ee-motion>=10mm",
        "maximum_candidate_motion_m": 0.012,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
