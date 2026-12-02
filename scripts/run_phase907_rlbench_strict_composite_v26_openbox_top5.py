#!/usr/bin/env python3
"""Full MT15 regression with accepted Slide and OpenBox sparse recovery."""

from __future__ import annotations

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = "open_box"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-after",
        "12",
        "--trajectory-route-alternate-tasks",
        TASK,
        "--trajectory-route-alternate-max-candidates",
        "5",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase907-strict-composite-v26-openbox-top5.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_box_top5_recovery_v26": {
        "task": TASK,
        "baseline_successes": 7,
        "candidate_successes": 8,
        "trials": 8,
        "new_success_seeds": [730076],
        "lost_success_seeds": [],
        "terminal_nontermination_steps": 12,
        "task_local_max_candidates": 5,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
