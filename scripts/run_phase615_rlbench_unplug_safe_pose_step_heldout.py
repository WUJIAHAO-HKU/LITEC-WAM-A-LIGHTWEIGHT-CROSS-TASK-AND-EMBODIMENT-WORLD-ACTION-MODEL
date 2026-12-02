#!/usr/bin/env python3
"""Held-out development gate for Phase614 Unplug safe pose steps."""

from __future__ import annotations

import run_phase614_rlbench_unplug_safe_pose_step_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase615-unplug-safe-pose-step-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "unplug_safe_pose_step": {
        **runner.POLICY_METADATA_EXTRA["unplug_safe_pose_step"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
