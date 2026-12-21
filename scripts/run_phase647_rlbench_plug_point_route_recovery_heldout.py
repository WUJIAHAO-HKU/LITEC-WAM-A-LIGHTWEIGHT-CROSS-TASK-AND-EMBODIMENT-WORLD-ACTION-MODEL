#!/usr/bin/env python3
"""Held-out development gate for Phase646 learned Plug recovery."""

from __future__ import annotations

import run_phase646_rlbench_plug_point_route_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase647-plug-point-route-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_point_route_stagnation_recovery": {
        **runner.POLICY_METADATA_EXTRA["plug_point_route_stagnation_recovery"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
