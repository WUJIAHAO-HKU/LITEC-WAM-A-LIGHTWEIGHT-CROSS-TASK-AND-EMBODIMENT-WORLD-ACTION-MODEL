#!/usr/bin/env python3
"""Put calibration gate for convergence-preserving directional WAM residuals."""

from __future__ import annotations

import os

import run_phase600_rlbench_put_settled_release_gate as base


TASK = "put_umbrella_in_umbrella_stand"
WEIGHTS = {"005": 0.05, "010": 0.10}
VARIANT = os.environ.get("PHASE608_WEIGHT", "010")
if VARIANT not in WEIGHTS:
    raise ValueError(f"unsupported Phase608 residual weight: {VARIANT}")
WEIGHT = WEIGHTS[VARIANT]

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-wam-residual-tasks", TASK,
        "--trajectory-route-wam-residual-weight", str(WEIGHT),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase608-put-directional-wam-residual-"
    f"w{VARIANT}-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "directional_route_wam_residual": {
        "task": TASK,
        "weight": WEIGHT,
        "route_step_magnitude_preserved": True,
        "residual_vanishes_with_route_error": True,
        "shared_backbone_frozen": True,
        "route_prior_source_episode_indices": [0, 63],
        "wam_adapter_train_episode_indices": [0, 63],
        "wam_adapter_selection_episode_indices": [64, 71],
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
