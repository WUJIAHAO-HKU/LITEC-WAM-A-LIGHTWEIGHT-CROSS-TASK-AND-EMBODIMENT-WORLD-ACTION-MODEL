#!/usr/bin/env python3
"""Heldout gate for accepted route-relative Plug carry compensation."""

from __future__ import annotations

import run_phase723_rlbench_plug_carry_offset_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase724-plug-carry-offset-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_carry_endpoint_compensation": {
        **runner.POLICY_METADATA_EXTRA["plug_carry_endpoint_compensation"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
