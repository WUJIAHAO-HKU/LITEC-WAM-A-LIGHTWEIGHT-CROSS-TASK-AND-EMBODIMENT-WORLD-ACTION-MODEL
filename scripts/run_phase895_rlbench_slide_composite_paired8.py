#!/usr/bin/env python3
"""Final paired gate for route-9 geometry plus route-33 quantization."""

from __future__ import annotations

import run_phase893_rlbench_slide_route9_paired8 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-alignment-quantize-route-indices",
        "33",
        "--trajectory-route-slide-alignment-quantization",
        "0.004",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase895-slide-composite-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase895_route33_alignment_quantization": {
        "route_index": 33,
        "quantization_m": 0.004,
        "paired_fixed_state_seeds": list(range(730072, 730080)),
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
