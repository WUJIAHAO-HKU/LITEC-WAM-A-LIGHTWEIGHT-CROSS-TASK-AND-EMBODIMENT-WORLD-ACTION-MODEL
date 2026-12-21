#!/usr/bin/env python3
"""Current EI-WAM baseline on verified PlugCharger development states."""

from __future__ import annotations

import shlex

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase789_rlbench_plug_state_bank"


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase790-plug-statebank-baseline.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase790_fixed_state_replay": {
        "state_bank": str(STATE_BANK),
        "variant": "baseline",
        "development_episode_indices": [72, 79],
        "maximum_train_route_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
