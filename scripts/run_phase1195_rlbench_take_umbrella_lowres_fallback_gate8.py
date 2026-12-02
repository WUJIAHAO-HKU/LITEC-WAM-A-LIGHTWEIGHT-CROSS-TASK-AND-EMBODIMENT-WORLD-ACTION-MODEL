#!/usr/bin/env python3
"""Gate the train-calibrated 64 px handle fallback on episodes 72--79."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("take_umbrella_out_of_umbrella_stand",)
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1195-take-umbrella-lowres-fallback-gate8.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1195_gate": {
    "task": "take_umbrella_out_of_umbrella_stand",
    "gate_episode_indices": [72, 79],
    "change": "train_calibrated_low_resolution_handle_fallback",
    "fallback_trigger": "strict_rgbd_handle_detector_empty",
    "acceptance": "8/8 and no parent-success regression",
    "optimization_episode_indices": [0, 63],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
