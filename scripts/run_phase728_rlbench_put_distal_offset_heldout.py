#!/usr/bin/env python3
"""Heldout gate for accepted route-relative PutUmbrella distal compensation."""

from __future__ import annotations

import run_phase727_rlbench_put_distal_offset_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase728-put-distal-offset-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_distal_endpoint_compensation": {
        **runner.POLICY_METADATA_EXTRA["put_distal_endpoint_compensation"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
