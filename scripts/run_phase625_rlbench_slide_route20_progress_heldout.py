#!/usr/bin/env python3
"""Held-out development gate for Phase624 route-masked Slide progress."""

from __future__ import annotations

import run_phase624_rlbench_slide_route20_progress_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase625-slide-route20-progress-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_route_reliability_hysteresis": {
        **runner.POLICY_METADATA_EXTRA["slide_route_reliability_hysteresis"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
