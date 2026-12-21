#!/usr/bin/env python3
"""Fixed-state selection for retrieval-gated full OpenFridge alignment."""

from __future__ import annotations

import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730064, 730072))
STATE_BANK = runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm", "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override", "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance", "0.045",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase958-open-fridge-retrieval-gated-full-ridge-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase958_open_fridge_retrieval_gated_full_ridge": {
        "state_bank": str(STATE_BANK),
        "artifact": str(RIDGE),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "maximum_xy_shift_m": 0.05,
        "maximum_apply_norm_m": 0.0,
        "fusion_override": 1.0,
        "minimum_retrieval_distance": 0.045,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
