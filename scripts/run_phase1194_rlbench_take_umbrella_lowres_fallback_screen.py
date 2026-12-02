#!/usr/bin/env python3
"""Screen the train-calibrated 64 px handle fallback on TakeUmbrella."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("take_umbrella_out_of_umbrella_stand",)
runner.SEEDS = (730077,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1194-take-umbrella-lowres-fallback-screen.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1194_screen": {
    "task": "take_umbrella_out_of_umbrella_stand", "seed": 730077,
    "change": "train_calibrated_low_resolution_handle_fallback",
    "fallback_trigger": "strict_rgbd_handle_detector_empty",
    "optimization_episode_indices": [0, 63],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
