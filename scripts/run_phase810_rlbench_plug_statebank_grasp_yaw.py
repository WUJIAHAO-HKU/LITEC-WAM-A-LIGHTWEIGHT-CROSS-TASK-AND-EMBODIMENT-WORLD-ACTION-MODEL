#!/usr/bin/env python3
"""Evaluate the symmetry-aware Plug grasp-yaw adapter on fixed dev states."""

from __future__ import annotations

import shlex

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase789_rlbench_plug_state_bank"
YAW_ADAPTER = runner.ROOT / "results/phase809_rlbench_plug_grasp_yaw/plug_grasp_yaw.npz"


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-grasp-yaw-adapter", str(YAW_ADAPTER),
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase810-plug-statebank-grasp-yaw.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase810_plug_grasp_yaw": {
        "state_bank": str(STATE_BANK),
        "artifact": str(YAW_ADAPTER),
        "trainable_parameters": 70,
        "stored_float_count": 19338,
        "activation_threshold_degrees": 30,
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
