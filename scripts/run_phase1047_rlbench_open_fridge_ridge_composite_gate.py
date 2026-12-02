#!/usr/bin/env python3
"""Fixed-state gate for composing the no-loss OpenFridge ridge with v31."""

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
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1047-open-fridge-ridge-composite-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1047_open_fridge_no_loss_ridge": {
        "fixed_state_baseline_successes": 4,
        "fixed_state_candidate_successes_expected": 5,
        "fixed_state_trials": 8,
        "baseline_success_seeds": [730072, 730076, 730077, 730078],
        "expected_new_success_seeds": [730079],
        "expected_lost_success_seeds": [],
        "artifact": str(RIDGE),
        "fusion_override": 1.0,
        "minimum_retrieval_distance": 0.045,
        "maximum_xy_shift_m": 0.05,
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
