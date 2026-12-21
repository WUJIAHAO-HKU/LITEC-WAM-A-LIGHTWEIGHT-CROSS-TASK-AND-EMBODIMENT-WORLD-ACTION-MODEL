#!/usr/bin/env python3
"""Selection-only screen for conservative OpenFridge recovery weights."""

from __future__ import annotations

import os

import run_phase873_rlbench_learned_recovery_selection as base


WEIGHT = float(os.environ["EIWAM_RECOVERY_WEIGHT"])
if WEIGHT not in {0.5, 0.75}:
    raise ValueError("EIWAM_RECOVERY_WEIGHT must be 0.5 or 0.75")

runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730068))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    flag = "--learned-contact-recovery-weight"
    index = command.index(flag)
    command[index + 1] = str(WEIGHT)
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase876-open-fridge-weight-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase876_recovery_weight_screen": {
        "task": "open_fridge",
        "weight": WEIGHT,
        "selection_episode_indices": [64, 67],
        "maximum_train_episode_index": 63,
        "used_for_parameter_selection": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
