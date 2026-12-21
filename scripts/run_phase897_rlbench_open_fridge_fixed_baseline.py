#!/usr/bin/env python3
"""Current Phase896 OpenFridge baseline on verified fixed reset states."""

from __future__ import annotations

import shlex

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase784_rlbench_open_fridge_state_bank"


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase897-open-fridge-fixed-baseline.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase897_open_fridge_fixed_baseline": {
        "state_bank": str(STATE_BANK),
        "task": TASK,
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
