#!/usr/bin/env python3
"""Held-out development gate for Phase618 forward-only Slide progress."""

from __future__ import annotations

import run_phase618_rlbench_slide_forward_only_progress_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase619-slide-forward-only-progress-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_forward_only_progress": {
        **runner.POLICY_METADATA_EXTRA["slide_forward_only_progress"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
