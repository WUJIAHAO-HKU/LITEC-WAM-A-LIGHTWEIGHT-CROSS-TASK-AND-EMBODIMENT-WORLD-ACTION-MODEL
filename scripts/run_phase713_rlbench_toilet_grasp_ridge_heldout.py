#!/usr/bin/env python3
"""Heldout-development confirmation for accepted ToiletSeatUp RGB-D alignment."""

from __future__ import annotations

import run_phase712_rlbench_toilet_grasp_ridge_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase713-toilet-grasp-ridge-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "toilet_grasp_ridge": {
        **runner.POLICY_METADATA_EXTRA["toilet_grasp_ridge"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
