#!/usr/bin/env python3
"""Held-out development gate for the Phase604 Plug recovery candidate."""

from __future__ import annotations

import run_phase604_rlbench_plug_visual_terminal_route_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase605-plug-visual-terminal-route-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": True,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
