#!/usr/bin/env python3
"""Held-out development gate for the Phase610 OpenFridge residual."""

from __future__ import annotations

import run_phase610_rlbench_open_fridge_directional_wam_residual_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase611-open-fridge-directional-wam-residual-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "directional_route_wam_residual": {
        **runner.POLICY_METADATA_EXTRA["directional_route_wam_residual"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
