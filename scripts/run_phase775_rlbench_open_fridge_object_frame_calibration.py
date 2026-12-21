#!/usr/bin/env python3
"""Closed-loop calibration for two selected OpenFridge object-frame heads."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
VARIANT = os.environ.get("PHASE775_VARIANT", "mean").strip().lower()
if VARIANT not in {"mean", "broad"}:
    raise ValueError("PHASE775_VARIANT must be mean or broad")
runner = base.runner
parent_policy_command = base.policy_command
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / f"open_fridge_grasp_ridge_{VARIANT}.npz"
)


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    deployed = str(runner.ROOT / "scripts/run_eiwam_rlbench.py")
    candidate = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase769_candidate.py")
    command[command.index(deployed)] = candidate
    return command + [
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.05",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase775-open-fridge-object-frame-{VARIANT}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase775_open_fridge_object_frame": {
        "variant": VARIANT,
        "artifact": str(RIDGE),
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "maximum_xy_shift_m": 0.05,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "simulator_privileged_state_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
