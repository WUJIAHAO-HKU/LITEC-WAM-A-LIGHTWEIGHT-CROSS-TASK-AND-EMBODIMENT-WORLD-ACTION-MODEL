#!/usr/bin/env python3
"""Full MT15 regression of two accepted sparse gates with fixed OpenFridge resets."""

from __future__ import annotations

import shlex

import run_phase1062_rlbench_champion_plus_openmic_gate as base


runner = base.runner
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
OPEN_FRIDGE_STATE_BANK = (
    runner.ROOT / "results/phase784_rlbench_open_fridge_state_bank"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-unplug-rank1-initial-route-indices",
        "16",
    ]


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    if task == "open_fridge":
        command += " --state-bank-root " + shlex.quote(str(OPEN_FRIDGE_STATE_BANK))
    return command


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1065-strict-composite-v33.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1065_strict_composite_v33": {
        "parent_champion": "results/phase913_rlbench_strict_composite_v28_put_sparse_body/summary.json",
        "open_microwave_sparse_gate": {"initial_route": 23, "rank": 2, "gate": "8/8"},
        "unplug_sparse_gate": {"initial_route": 16, "rank": 1, "gate": "8/8"},
        "fixed_state_tasks": {"open_fridge": str(OPEN_FRIDGE_STATE_BANK)},
        "other_tasks": "unchanged Phase913 protocol",
        "acceptance": "strictly_more_than_97_of_120_with_no_protocol_violation",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not OPEN_FRIDGE_STATE_BANK.exists():
        raise FileNotFoundError(OPEN_FRIDGE_STATE_BANK)
    runner.main()
