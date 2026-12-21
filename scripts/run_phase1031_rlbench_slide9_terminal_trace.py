#!/usr/bin/env python3
"""Trace terminal train-reference association on the failed Slide state."""

from __future__ import annotations

import run_phase1030_rlbench_slide9_terminal_reference_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1031-slide9-terminal-trace.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1031_slide9_terminal_trace": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "trace_temporal_candidates": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
