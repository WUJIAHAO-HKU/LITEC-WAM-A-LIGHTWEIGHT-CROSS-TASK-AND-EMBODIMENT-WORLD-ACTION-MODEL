#!/usr/bin/env python3
"""Independent development confirmation of the Phase549 PlugCharger search."""

from __future__ import annotations

import run_phase549_rlbench_plug_insertion_search_calibration as calibration


runner = calibration.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase550-plug-insertion-search-heldout.v1"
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
