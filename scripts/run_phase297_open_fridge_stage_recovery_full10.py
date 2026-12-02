#!/usr/bin/env python3
"""Evaluate OpenFridge stage recovery on all ten fixed train-heldout seeds."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase297_rlbench_open_fridge_stage_recovery_full10"
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 8
base.PORT_BASE = 18500
base.DISPLAY_BASE = 1740
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    if task == "open_fridge":
        command += ["--trajectory-route-open-fridge-stage-recovery"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
