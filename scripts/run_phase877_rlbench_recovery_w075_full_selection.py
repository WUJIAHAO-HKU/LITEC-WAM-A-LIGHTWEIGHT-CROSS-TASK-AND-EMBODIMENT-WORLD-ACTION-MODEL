#!/usr/bin/env python3
"""Full 64--71 selection gate for the screened 0.75 recovery weight."""

from __future__ import annotations

import run_phase873_rlbench_learned_recovery_selection as base


WEIGHT = 0.75
runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730072))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    flag = "--learned-contact-recovery-weight"
    index = command.index(flag)
    command[index + 1] = str(WEIGHT)
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase877-open-fridge-w075-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase877_screened_recovery_selection": {
        "task": "open_fridge",
        "weight": WEIGHT,
        "weight_screen_episode_indices": [64, 67],
        "full_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "screen_result": "2/4",
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
