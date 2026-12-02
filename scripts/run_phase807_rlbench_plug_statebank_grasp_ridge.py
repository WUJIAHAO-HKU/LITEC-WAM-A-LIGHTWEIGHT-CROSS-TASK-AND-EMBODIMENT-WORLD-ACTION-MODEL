#!/usr/bin/env python3
"""Evaluate the 33-parameter Plug grasp ridge on fixed development states."""

from __future__ import annotations

import shlex

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase789_rlbench_plug_state_bank"
GRASP_RIDGE = runner.ROOT / "results/phase806_rlbench_plug_grasp_ridge/plug_grasp_ridge.npz"


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-grasp-ridge", str(GRASP_RIDGE),
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase807-plug-statebank-grasp-ridge.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase807_plug_grasp_ridge": {
        "state_bank": str(STATE_BANK),
        "artifact": str(GRASP_RIDGE),
        "adapter_parameters": 33,
        "development_episode_indices": [72, 79],
        "maximum_train_route_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
