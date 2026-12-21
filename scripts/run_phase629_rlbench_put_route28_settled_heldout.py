#!/usr/bin/env python3
"""Held-out development gate for Phase628 route-masked Put release."""

from __future__ import annotations

import run_phase628_rlbench_put_route28_settled_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase629-put-route28-settled-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_route_reliability_release": {
        **runner.POLICY_METADATA_EXTRA["put_route_reliability_release"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
