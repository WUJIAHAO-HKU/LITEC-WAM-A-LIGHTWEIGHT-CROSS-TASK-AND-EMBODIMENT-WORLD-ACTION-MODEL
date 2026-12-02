#!/usr/bin/env python3
"""Regression gate for Plug RGB-D endpoint fusion on known-success seed 66."""

from __future__ import annotations

import run_phase1286_rlbench_plug_keypoint_rgbd_seed68 as base


runner = base.runner
runner.SEEDS = (730066,)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1287-plug-keypoint-rgbd-seed66.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1287_known_success_regression_gate": {
        "episode_indices": [66, 66],
        "baseline_phase1262_success": True,
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
