#!/usr/bin/env python3
"""Held-out development gate for the selected PutUmbrella correction."""

from __future__ import annotations

import run_phase650_rlbench_put_point_route_phase_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase651-put-point-route-{base.VARIANT}-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_point_route_phase_correction": {
        **runner.POLICY_METADATA_EXTRA["put_point_route_phase_correction"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
