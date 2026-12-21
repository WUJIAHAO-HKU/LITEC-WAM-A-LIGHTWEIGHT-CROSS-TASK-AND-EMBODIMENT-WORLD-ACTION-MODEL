#!/usr/bin/env python3
"""Episode9 probe rejecting wrist-moving false handle candidates."""

from __future__ import annotations

import run_phase1027_rlbench_slide_force9_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-temporal-static-alignment-route-indices", "9",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1028-slide9-temporal-static.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1028_slide9_temporal_static": {
        "task": "slide_cabinet_open", "seed": 730079,
        "forced_train_route": 9,
        "candidate_gate": "world-static-over-ee-motion>=10mm",
        "maximum_candidate_motion_m": 0.012,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
