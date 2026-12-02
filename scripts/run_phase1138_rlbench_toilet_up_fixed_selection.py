#!/usr/bin/env python3
"""Verified fixed-state ToiletSeatUp selection baseline."""

from __future__ import annotations

import shlex

import run_phase1134_rlbench_toilet_up_champion_selection as base


runner = base.runner
STATE_BANK = runner.ROOT / "results/phase1137_rlbench_toilet_state_bank"
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1138-toilet-up-fixed-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1138_verified_toilet_state_bank": {
        "state_bank": str(STATE_BANK),
        "entries": 16,
        "verified_entries": 16,
        "offline_selection_episode_indices": [64, 71],
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not STATE_BANK.exists():
        raise FileNotFoundError(STATE_BANK)
    runner.main()
