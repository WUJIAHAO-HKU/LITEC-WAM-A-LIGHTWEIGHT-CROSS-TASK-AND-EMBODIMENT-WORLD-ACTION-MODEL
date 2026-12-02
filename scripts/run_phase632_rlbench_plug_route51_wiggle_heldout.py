#!/usr/bin/env python3
"""Held-out development gate for Phase631 route-51 Plug recovery."""

from __future__ import annotations

import run_phase631_rlbench_plug_route51_wiggle_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase632-plug-route51-wiggle-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_route_reliability_recovery": {
        **runner.POLICY_METADATA_EXTRA["plug_route_reliability_recovery"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
