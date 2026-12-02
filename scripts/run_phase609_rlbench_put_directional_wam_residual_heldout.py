#!/usr/bin/env python3
"""Held-out development gate for the selected Phase608 directional residual."""

from __future__ import annotations

import os


os.environ["PHASE577_SPLIT"] = "heldout"

import run_phase608_rlbench_put_directional_wam_residual_calibration as base  # noqa: E402


runner = base.runner
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase609-put-directional-wam-residual-"
    f"w{base.VARIANT}-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "directional_route_wam_residual": {
        **runner.POLICY_METADATA_EXTRA["directional_route_wam_residual"],
        "heldout_development_used": True,
        "heldout_development_episode_indices": [76, 79],
    },
}


if __name__ == "__main__":
    runner.main()
