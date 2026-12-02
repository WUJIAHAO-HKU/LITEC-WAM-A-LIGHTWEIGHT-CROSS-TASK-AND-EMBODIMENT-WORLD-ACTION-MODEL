#!/usr/bin/env python3
"""Fixed-state SlideCabinet route-9 decoupled detection/grasp test."""

from __future__ import annotations

import os


os.environ["PHASE885_VARIANT"] = "ref9"
import run_phase885_rlbench_slide_route9_broad as base  # noqa: E402


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-global-fallback-max-shift",
        "0.13",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase892-slide-route9-decoupled.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase892_route9_decoupled_geometry": {
        "detection_prior": "selected-route-local",
        "grasp_world_offset_reference_index": 9,
        "maximum_route_correction_m": 0.13,
        "paired_fixed_state_seed": 730074,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
