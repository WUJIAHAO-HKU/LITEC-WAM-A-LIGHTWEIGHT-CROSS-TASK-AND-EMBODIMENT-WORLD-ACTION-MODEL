#!/usr/bin/env python3
"""Core paired check for monotonic progress plus gated 5 cm RGB-D alignment."""

from __future__ import annotations

import run_phase971_rlbench_open_fridge_forward_only_selection as base


runner = base.runner
runner.SEEDS = (730065, 730066)
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm", "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override", "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance", "0.045",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase973-open-fridge-forward-ridge-core2.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase973_forward_ridge_core2": {
        "state_bank": str(base.base.STATE_BANK),
        "paired_seeds": [730065, 730066],
        "expected_preserved_seed": 730065,
        "expected_gained_seed": 730066,
        "maximum_train_episode_index": 63,
        "visual_progress_is_monotonic": True,
        "ridge_maximum_xy_shift_m": 0.05,
        "ridge_minimum_retrieval_distance": 0.045,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
