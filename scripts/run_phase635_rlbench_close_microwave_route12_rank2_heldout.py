#!/usr/bin/env python3
"""Held-out development gate for Phase634 CloseMicrowave fallback."""

from __future__ import annotations

import run_phase634_rlbench_close_microwave_route12_rank2_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase635-close-microwave-route12-rank2-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_route_reliability_fallback": {
        **runner.POLICY_METADATA_EXTRA["close_microwave_route_reliability_fallback"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
