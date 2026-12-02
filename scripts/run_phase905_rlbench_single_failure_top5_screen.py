#!/usr/bin/env python3
"""Screen one MT15 failure with task-isolated terminal top-5 recovery."""

from __future__ import annotations

import os

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = os.environ["PHASE905_TASK"]
SEED = int(os.environ["PHASE905_SEED"])
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (SEED,)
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase905-single-failure-top5-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase905_single_failure_top5_screen": {
        "task": TASK,
        "seed": SEED,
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
