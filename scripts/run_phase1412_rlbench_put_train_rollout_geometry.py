#!/usr/bin/env python3
"""Collect train-only PutUmbrella controller rollouts with geometry labels."""

from __future__ import annotations

import run_phase1279_rlbench_put_body_missing_fallback_gate as base


runner = base.runner
runner.SEEDS = tuple(range(730000, 730032))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1412-put-train-rollout-geometry.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1412_train_rollout_geometry_collection": {
        "task": "put_umbrella_in_umbrella_stand",
        "optimization_episode_indices": [0, 31],
        "export_stride": 2,
        "runtime_policy_privileged_state_used": False,
        "exported_training_only_labels": [
            "umbrella_pose",
            "umbrella_mesh_surface",
            "success_sensor_position",
            "grasped",
            "detected",
        ],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
