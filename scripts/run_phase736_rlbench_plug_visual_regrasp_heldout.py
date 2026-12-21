#!/usr/bin/env python3
"""Heldout gate for accepted RGB-D-relocated Plug regrasp."""

from __future__ import annotations

import run_phase735_rlbench_plug_visual_regrasp_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase736-plug-visual-regrasp-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_silver_tip_visual_regrasp": {
        **runner.POLICY_METADATA_EXTRA["plug_silver_tip_visual_regrasp"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
