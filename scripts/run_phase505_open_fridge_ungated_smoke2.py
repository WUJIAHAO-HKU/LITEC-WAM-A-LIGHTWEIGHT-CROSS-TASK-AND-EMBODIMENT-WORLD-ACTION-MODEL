#!/usr/bin/env python3
"""Train-heldout smoke test for removing two OpenFridge route-index gates."""

from __future__ import annotations

import run_phase492_unified_mt15_trainheldout as phase492


runner = phase492.runner
runner.OUT = runner.ROOT / "results/phase505_rlbench_open_fridge_ungated_smoke2"
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730081, 730088)
runner.PARALLEL = 2
runner.PORT_BASE = 22400
runner.DISPLAY_BASE = 4500
parent_policy_command = runner.policy_command


def _remove_value_option(command: list[str], option: str) -> None:
    if option not in command:
        raise RuntimeError(f"expected inherited option is missing: {option}")
    index = command.index(option)
    if index + 1 >= len(command) or command[index + 1].startswith("--"):
        raise RuntimeError(f"expected one value after inherited option: {option}")
    del command[index : index + 2]


def policy_command(task: str, port: int) -> list[str]:
    command = parent_policy_command(task, port)
    _remove_value_option(
        command, "--trajectory-route-open-fridge-base-only-route-indices"
    )
    _remove_value_option(
        command, "--trajectory-route-open-fridge-rank4-initial-route-indices"
    )
    return command


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
