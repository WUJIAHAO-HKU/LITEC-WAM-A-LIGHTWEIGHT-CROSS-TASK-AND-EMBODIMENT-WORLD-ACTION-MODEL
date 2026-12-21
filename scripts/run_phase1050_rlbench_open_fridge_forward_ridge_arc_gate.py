#!/usr/bin/env python3
"""Reproduce the no-loss OpenFridge +1 branch on the current composite."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.runner.policy_command
RIDGE = (
    runner.ROOT
    / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "open_fridge",
        "--trajectory-route-open-fridge-grasp-ridge",
        str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift",
        "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm",
        "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override",
        "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance",
        "0.045",
        "--trajectory-route-open-fridge-arc-extension",
        "0.010",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1050-open-fridge-forward-ridge-arc-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1050_open_fridge_forward_ridge_arc": {
        "fixed_state_trials": 8,
        "fixed_state_baseline_successes": 4,
        "expected_candidate_successes": 5,
        "expected_new_success_seeds": [730075],
        "expected_lost_success_seeds": [],
        "visual_progress": "forward-only",
        "ridge_maximum_xy_shift_m": 0.05,
        "ridge_minimum_retrieval_distance": 0.045,
        "terminal_arc_extension_m": 0.010,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not RIDGE.exists():
        raise FileNotFoundError(RIDGE)
    runner.main()
