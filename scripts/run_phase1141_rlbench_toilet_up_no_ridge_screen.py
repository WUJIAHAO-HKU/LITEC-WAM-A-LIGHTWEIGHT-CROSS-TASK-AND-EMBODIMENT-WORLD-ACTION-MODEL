#!/usr/bin/env python3
"""Fixed-state ablation of the legacy ToiletSeatUp grasp ridge."""

from __future__ import annotations

import run_phase1138_rlbench_toilet_up_fixed_selection as base


runner = base.runner
runner.SEEDS = (730064, 730065, 730066, 730069)
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def _remove_option(command: list[str], option: str, values: int) -> None:
    while option in command:
        index = command.index(option)
        del command[index : index + 1 + values]


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    _remove_option(command, "--trajectory-route-toilet-grasp-ridge", 1)
    _remove_option(command, "--trajectory-route-toilet-grasp-ridge-max-shift", 1)
    return command


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 120"
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1141-toilet-up-no-ridge-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1141_legacy_grasp_ridge_ablation": {
        "fixed_selection_failure_seeds": [730064, 730065, 730066, 730069],
        "legacy_grasp_ridge_enabled": False,
        "screen_max_steps": 120,
        "not_an_acceptance_gate": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
