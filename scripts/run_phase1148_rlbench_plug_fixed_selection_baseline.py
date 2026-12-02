#!/usr/bin/env python3
"""Verified fixed-state PlugCharger baseline on selection episodes 64--71."""

from __future__ import annotations

import shlex

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
STATE_BANK = runner.ROOT / "results/phase1147_rlbench_plug_state_bank"
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1148-plug-fixed-selection-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1148_verified_plug_state_bank": {
        "state_bank": str(STATE_BANK),
        "entries": 16,
        "verified_entries": 16,
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_route_episode_index": 63,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not STATE_BANK.exists():
        raise FileNotFoundError(STATE_BANK)
    runner.main()
