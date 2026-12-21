#!/usr/bin/env python3
"""Full MT15 regression stacking accepted Put and OpenFridge adapters."""

from __future__ import annotations

import run_phase919_rlbench_strict_composite_v29_endpoint_rank0 as base


runner = base.runner
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open", "open_fridge",
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm", "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override", "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance", "0.045",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase977-strict-composite-v31-endpoint-forward-ridge.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_fridge_forward_ridge_v31": {
        "selection_decision": (
            "results/phase974_rlbench_open_fridge_forward_ridge_selection/"
            "paired_summary.json"
        ),
        "development_decision": (
            "results/phase975_rlbench_open_fridge_forward_ridge_gate/"
            "paired_summary.json"
        ),
        "stacked_with_accepted_put_endpoint_adapter": True,
        "visual_progress_is_monotonic": True,
        "ridge_artifact": str(RIDGE),
        "ridge_maximum_xy_shift_m": 0.05,
        "ridge_minimum_retrieval_distance": 0.045,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
