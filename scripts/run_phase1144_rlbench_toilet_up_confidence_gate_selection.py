#!/usr/bin/env python3
"""Fixed-state selection test for a task-local ToiletSeatUp rank-1 gate."""

from __future__ import annotations

import run_phase1138_rlbench_toilet_up_fixed_selection as base


runner = base.runner
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-rank1-initial-route-indices",
        "63",
        "--trajectory-route-toilet-rank1-max-retrieval-distance",
        "0.135",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 120"
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1144-toilet-up-confidence-gate-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1144_toilet_rank1_confidence_gate": {
        "nearest_train_episode_indices": [63],
        "maximum_retrieval_distance": 0.135,
        "fallback_retrieval_rank_zero_based": 1,
        "offline_selection_episode_indices": [64, 71],
        "screen_max_steps": 120,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
