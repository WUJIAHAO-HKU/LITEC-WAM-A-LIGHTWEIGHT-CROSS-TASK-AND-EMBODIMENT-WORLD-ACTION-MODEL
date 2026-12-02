#!/usr/bin/env python3
"""Eight-state regression for task-isolated OpenBox terminal top-5 recovery."""

from __future__ import annotations

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = "open_box"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase906-open-box-top5-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase906_open_box_top5_gate": {
        "task": TASK,
        "terminal_nontermination_steps": 12,
        "task_local_max_candidates": 5,
        "screened_failure_seed": 730076,
        "screened_failure_result": "success_at_step_104",
        "maximum_train_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
