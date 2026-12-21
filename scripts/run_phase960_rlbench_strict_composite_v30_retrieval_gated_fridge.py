#!/usr/bin/env python3
"""Full MT15 regression for retrieval-gated full OpenFridge alignment."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
parent_policy_command = base.policy_command
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)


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
    "sparseroute-wam.rlbench-phase960-strict-composite-v30-retrieval-gated-fridge.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_fridge_retrieval_gated_full_ridge_v30": {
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
    runner.main()
