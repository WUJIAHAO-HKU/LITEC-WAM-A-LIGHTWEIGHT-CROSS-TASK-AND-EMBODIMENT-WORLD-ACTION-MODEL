#!/usr/bin/env python3
"""Eight-state paired gate for the accepted route-9 decoupled geometry."""

from __future__ import annotations

import os


os.environ["PHASE883_VARIANT"] = "sparse_wide20"
import run_phase883_rlbench_slide_fixed_variants as base  # noqa: E402


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-broad-handle-route-indices",
        "9",
        "--trajectory-route-slide-broad-handle-grasp-reference-index",
        "9",
        "--trajectory-route-slide-global-fallback-max-shift",
        "0.13",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase893-slide-route9-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase893_route9_decoupled_geometry_gate": {
        "detection_prior": "selected-route-local",
        "grasp_world_offset_reference_index": 9,
        "route_allowlist": [9],
        "maximum_route_correction_m": 0.13,
        "paired_fixed_state_seeds": list(range(730072, 730080)),
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
