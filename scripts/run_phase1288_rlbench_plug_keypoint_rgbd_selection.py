#!/usr/bin/env python3
"""Eight-seed paired selection gate for Plug RGB-D endpoint fusion."""

from __future__ import annotations

import run_phase1286_rlbench_plug_keypoint_rgbd_seed68 as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1288-plug-keypoint-rgbd-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1288_paired_selection_gate": {
        "episode_indices": [64, 71],
        "baseline_phase1262_successes": 2,
        "baseline_phase1262_trials": 8,
        "baseline_success_seeds": [730065, 730066],
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
