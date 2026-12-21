#!/usr/bin/env python3
"""Calibration for Plug task-aware alternate-route cursor recovery."""

from __future__ import annotations

import run_phase677_rlbench_plug_forced_cursor_recovery_calibration as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase682-plug-alternate-cursor-recovery-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_task_aware_alternate_routes": {
        "maximum_train_only_candidates": 3,
        "preserve_query_aligned_grasp_and_terminal_pose": True,
        "calibration_only": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
