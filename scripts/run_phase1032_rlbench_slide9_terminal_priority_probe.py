#!/usr/bin/env python3
"""Probe terminal train-reference priority over handle-segment motion score."""

from __future__ import annotations

import run_phase1031_rlbench_slide9_terminal_trace as base

runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1032-slide9-terminal-priority.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1032_slide9_terminal_priority": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "forced_train_route": 9,
        "terminal_train_reference_priority": True,
        "grasp_geometry": "selected_train_route_exact",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
