#!/usr/bin/env python3
"""Second protocol-safe screen of train-only Plug endpoint XYZ plus orientation."""

from __future__ import annotations

import run_phase1283_rlbench_plug_keypoint_pose_seed64 as base


runner = base.runner
runner.SEEDS = (730067,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1284-plug-keypoint-pose-seed67.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1284_independent_pose_screen": {
        "episode_indices": [67, 67],
        "maximum_train_episode_index": 63,
        "repeated_seed_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
