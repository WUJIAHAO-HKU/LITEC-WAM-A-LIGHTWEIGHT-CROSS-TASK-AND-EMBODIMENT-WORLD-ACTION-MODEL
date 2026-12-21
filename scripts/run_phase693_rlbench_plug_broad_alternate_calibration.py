#!/usr/bin/env python3
"""Calibration for Plug recovery after enabling broad train-only fallbacks."""

from __future__ import annotations

import run_phase691_rlbench_plug_large_delta_calibration as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase693-plug-broad-alternate-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_broad_alternate_candidate_fix": {
        "primary_route": "narrow_directed_axis_train_only",
        "fallback_routes": "broad_task_aware_train_only_topk",
        "maximum_train_only_candidates": 3,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
