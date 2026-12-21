#!/usr/bin/env python3
"""Smoke-test observation-triggered OpenFridge rank-2 fallback on seed 82."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase346_rlbench_open_fridge_seed82_rank2_fallback"
base.SEEDS = (730082,)
base.PARALLEL = 1
base.PORT_BASE = 19070
base.DISPLAY_BASE = 2220
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-open-fridge-stage-recovery",
        "--trajectory-route-open-fridge-rank2-fallback",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
