#!/usr/bin/env python3
"""Confidence-gated OpenFridge object-frame head on frozen states."""

from __future__ import annotations

import shlex

import run_phase779_rlbench_open_fridge_confidence_gate as base


runner = base.runner
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase784_rlbench_open_fridge_state_bank"


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase783-open-fridge-statebank-gated.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase783_fixed_state_replay": {
        "state_bank": str(STATE_BANK), "variant": "gated_broad",
        "development_episode_indices": [72, 79],
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
