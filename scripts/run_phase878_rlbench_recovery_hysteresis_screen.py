#!/usr/bin/env python3
"""Selection-only screen for short temporal OpenFridge recovery segments."""

from __future__ import annotations

import os

import run_phase873_rlbench_learned_recovery_selection as base


HYSTERESIS_STEPS = int(os.environ["EIWAM_RECOVERY_HYSTERESIS_STEPS"])
if HYSTERESIS_STEPS not in {2, 3}:
    raise ValueError("EIWAM_RECOVERY_HYSTERESIS_STEPS must be 2 or 3")

runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730068))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    weight_flag = "--learned-contact-recovery-weight"
    command[command.index(weight_flag) + 1] = "0.75"
    command += [
        "--learned-contact-recovery-hysteresis-steps",
        str(HYSTERESIS_STEPS),
        "--learned-contact-recovery-hysteresis-decay",
        "0.5",
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase878-open-fridge-hysteresis-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase878_temporal_recovery_screen": {
        "task": "open_fridge",
        "weight": 0.75,
        "hysteresis_steps": HYSTERESIS_STEPS,
        "hysteresis_decay": 0.5,
        "selection_episode_indices": [64, 67],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
