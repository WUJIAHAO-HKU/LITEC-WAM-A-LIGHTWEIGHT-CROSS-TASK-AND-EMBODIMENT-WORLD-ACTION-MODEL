#!/usr/bin/env python3
"""OpenFridge calibration for a convergence-preserving WAM route residual."""

from __future__ import annotations

import run_phase596_rlbench_strict_composite_v4 as base


TASK = "open_fridge"
WEIGHT = 0.10
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-wam-residual-tasks", TASK,
        "--trajectory-route-wam-residual-weight", str(WEIGHT),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase610-open-fridge-directional-wam-residual-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "directional_route_wam_residual": {
        "task": TASK,
        "weight": WEIGHT,
        "route_step_magnitude_preserved": True,
        "residual_vanishes_with_route_error": True,
        "shared_backbone_frozen": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
