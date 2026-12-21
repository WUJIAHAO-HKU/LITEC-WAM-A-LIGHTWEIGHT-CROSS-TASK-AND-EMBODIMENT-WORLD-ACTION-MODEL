#!/usr/bin/env python3
"""Low-contention full MT15 regression of the accepted phase815 policy."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-after",
        "12",
        "--trajectory-route-alternate-tasks",
        "close_microwave",
        "--trajectory-route-alternate-max-candidates",
        "5",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase818-strict-composite-v23-low-contention.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_close_microwave_top5_recovery": {
        "selection_decision": (
            "results/phase814_rlbench_close_microwave_top5_decision/decision.json"
        ),
        "baseline_successes": 6,
        "candidate_successes": 8,
        "trials": 8,
        "new_success_seeds": [730074, 730079],
        "lost_success_seeds": [],
        "terminal_nontermination_steps": 12,
        "task_local_max_candidates": 5,
        "task_allowlist": ["close_microwave"],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "phase818_low_contention_replication": {
        "policy_identical_to_phase815": True,
        "purpose": "separate policy quality from concurrent simulator contact instability",
        "maximum_parallel_rollouts": 2,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": False,
    },
}


if __name__ == "__main__":
    runner.main()
