#!/usr/bin/env python3
"""Development gate for the combined monotonic-progress/RGB-D policy."""

from __future__ import annotations

import run_phase898_rlbench_open_fridge_forward_only as base


runner = base.runner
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
    "sparseroute-wam.rlbench-phase975-open-fridge-forward-ridge-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase975_forward_ridge_development_gate": {
        "state_bank": str(base.base.STATE_BANK),
        "development_episode_indices": [72, 79],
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
