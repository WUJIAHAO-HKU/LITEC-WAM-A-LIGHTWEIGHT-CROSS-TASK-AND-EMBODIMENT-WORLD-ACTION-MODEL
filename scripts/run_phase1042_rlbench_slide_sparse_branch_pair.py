#!/usr/bin/env python3
"""Paired Slide probe: preserve natural route-9 success and recover route 52."""

from __future__ import annotations

import run_phase1038_rlbench_slide_gated_se2_fixed8 as base


runner = base.runner
runner.SEEDS = (730074, 730079)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1042-slide-sparse-branch-pair.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1042_slide_sparse_branch_pair": {
        "preservation_seed": 730074,
        "recovery_seed": 730079,
        "enhancements_require_forced_route_branch": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
