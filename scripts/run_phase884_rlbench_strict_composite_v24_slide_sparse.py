#!/usr/bin/env python3
"""Full MT15 regression with task- and route-isolated SlideCabinet recovery."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-global-fallback-max-shift",
        "0.08",
        "--trajectory-route-slide-preclose-reach-gate",
        "0.015",
        "--trajectory-route-slide-pull-extension",
        "0.020",
        "--trajectory-route-slide-wide-recovery-route-indices",
        "3",
        "9",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase884-strict-composite-v24-slide-sparse.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_route_isolated_sparse_recovery": {
        "paired_fixed_state_baseline_successes": 5,
        "paired_fixed_state_candidate_successes": 6,
        "paired_fixed_state_trials": 8,
        "new_success_seeds": [730072],
        "lost_success_seeds": [],
        "wide_recovery_route_indices": [3, 9],
        "global_fallback_max_shift_m": 0.08,
        "preclose_reach_gate_m": 0.015,
        "demonstrated_pull_extension_m": 0.020,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
