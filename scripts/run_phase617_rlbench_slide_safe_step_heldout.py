#!/usr/bin/env python3
"""Held-out development gate for the Phase616 Slide safe step."""

from __future__ import annotations

import run_phase616_rlbench_slide_safe_step_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase617-slide-safe-step-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_safe_step": {
        **runner.POLICY_METADATA_EXTRA["slide_safe_step"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
