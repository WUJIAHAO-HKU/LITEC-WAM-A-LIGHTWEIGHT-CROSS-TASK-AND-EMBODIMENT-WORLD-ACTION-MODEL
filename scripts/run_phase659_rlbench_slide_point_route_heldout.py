#!/usr/bin/env python3
"""Held-out development gate for the selected SlideCabinetOpen action head."""

from __future__ import annotations

import run_phase658_rlbench_slide_point_route_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase659-slide-point-route-{base.VARIANT}-heldout.v1"
)
runner.POLICY_METADATA_EXTRA[
    "slide_point_route_correction"
]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
