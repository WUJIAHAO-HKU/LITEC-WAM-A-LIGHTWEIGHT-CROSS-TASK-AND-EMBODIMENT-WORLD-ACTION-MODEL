#!/usr/bin/env python3
"""Single-state screen for task-isolated PutUmbrella terminal top-5 recovery."""

from __future__ import annotations

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730072,)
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase910-put-umbrella-top5-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase910_put_umbrella_top5_screen": {
        "task": TASK,
        "seed": 730072,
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
