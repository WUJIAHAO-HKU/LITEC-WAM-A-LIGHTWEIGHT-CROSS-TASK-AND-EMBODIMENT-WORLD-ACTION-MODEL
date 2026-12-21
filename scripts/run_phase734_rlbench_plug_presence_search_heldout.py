#!/usr/bin/env python3
"""Heldout gate for accepted silver-tip bounded Plug grasp search."""

from __future__ import annotations

import run_phase733_rlbench_plug_presence_search_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase734-plug-presence-search-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_silver_tip_bounded_grasp_search": {
        **runner.POLICY_METADATA_EXTRA["plug_silver_tip_bounded_grasp_search"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
