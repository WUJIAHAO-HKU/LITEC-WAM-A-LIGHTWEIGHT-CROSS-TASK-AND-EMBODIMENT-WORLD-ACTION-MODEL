#!/usr/bin/env python3
"""Current-source calibration of the train-only PlugCharger insertion search."""

from __future__ import annotations

import os


os.environ["PHASE537_VARIANT"] = "insertion_search"

import run_phase537_rlbench_plug_calibration as calibration  # noqa: E402


runner = calibration.runner
runner.SEEDS = tuple(range(730072, 730076))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase549-plug-insertion-search-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "trajectory_route_configuration": "phase549_current_source_insertion_search_v1",
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
