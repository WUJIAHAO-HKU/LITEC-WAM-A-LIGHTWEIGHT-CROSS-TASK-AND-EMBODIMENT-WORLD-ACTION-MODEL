#!/usr/bin/env python3
"""Full MT15 regression with robust route-isolated SlideCabinet recovery."""

from __future__ import annotations

import run_phase884_rlbench_strict_composite_v24_slide_sparse as base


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
        "--trajectory-route-slide-alignment-quantize-route-indices",
        "33",
        "--trajectory-route-slide-alignment-quantization",
        "0.004",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase896-strict-composite-v25-slide-robust.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_slide_route_robustification_v25": {
        "paired_fixed_state_baseline_successes": 6,
        "paired_fixed_state_candidate_successes": 7,
        "paired_fixed_state_trials": 8,
        "new_success_seeds": [730074],
        "lost_success_seeds": [],
        "route9_detection_prior": "selected-route-local",
        "route9_grasp_world_offset_reference_index": 9,
        "route9_maximum_correction_m": 0.13,
        "route33_alignment_quantization_m": 0.004,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
