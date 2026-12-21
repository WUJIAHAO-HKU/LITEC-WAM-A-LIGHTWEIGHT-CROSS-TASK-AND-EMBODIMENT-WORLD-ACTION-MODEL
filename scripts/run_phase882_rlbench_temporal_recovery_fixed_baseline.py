#!/usr/bin/env python3
"""Frozen Phase829 OpenFridge baseline on fixed selection reset states."""

from __future__ import annotations

import shlex

import run_phase829_rlbench_strict_composite_v26_taskisolated as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730064, 730072))
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase882-fixed-selection-baseline.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase882_fixed_selection_baseline": {
        "state_bank": str(STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
