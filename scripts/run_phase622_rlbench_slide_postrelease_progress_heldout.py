#!/usr/bin/env python3
"""Held-out development gate for Phase621 post-release Slide progress."""

from __future__ import annotations

import run_phase621_rlbench_slide_postrelease_progress_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase622-slide-postrelease-progress-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_postrelease_progress_hysteresis": {
        **runner.POLICY_METADATA_EXTRA["slide_postrelease_progress_hysteresis"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
