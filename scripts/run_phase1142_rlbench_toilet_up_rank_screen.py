#!/usr/bin/env python3
"""Fast fixed-state alternate sparse-route screen for ToiletSeatUp."""

from __future__ import annotations

import os

import run_phase1138_rlbench_toilet_up_fixed_selection as base


RANK = int(os.environ["PHASE1142_RANK"])
if RANK not in {1, 2, 3, 4}:
    raise ValueError("unsupported Phase1142 retrieval rank")

runner = base.runner
runner.SEEDS = (730064, 730065, 730066, 730069)
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank", str(RANK),
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 120"
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1142-toilet-up-rank-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1142_alternate_sparse_route_screen": {
        "retrieval_rank_zero_based": RANK,
        "fixed_selection_failure_seeds": [730064, 730065, 730066, 730069],
        "screen_max_steps": 120,
        "not_an_acceptance_gate": True,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
