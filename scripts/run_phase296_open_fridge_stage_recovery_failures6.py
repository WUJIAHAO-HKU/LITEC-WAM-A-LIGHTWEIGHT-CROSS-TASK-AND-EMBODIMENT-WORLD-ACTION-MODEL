#!/usr/bin/env python3
"""Evaluate OpenFridge stage recovery on the six strict held-out failure seeds."""

from __future__ import annotations

from pathlib import Path

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase296_rlbench_open_fridge_stage_recovery_failures6"
base.SEEDS = (730082, 730084, 730087, 730083, 730085, 730089)
base.PARALLEL = 6
base.PORT_BASE = 18430
base.DISPLAY_BASE = 1720
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    if task == "open_fridge":
        command += ["--trajectory-route-open-fridge-stage-recovery"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
