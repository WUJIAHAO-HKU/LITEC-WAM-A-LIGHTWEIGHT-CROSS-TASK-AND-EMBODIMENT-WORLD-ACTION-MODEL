#!/usr/bin/env python3
"""Test the second train-only OpenFridge route on three fixed failure seeds."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase309_rlbench_open_fridge_rank1_smoke3"
base.SEEDS = (730082, 730085, 730087)
base.PARALLEL = 3
base.PORT_BASE = 18760
base.DISPLAY_BASE = 1900
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += ["--trajectory-route-rank", "1"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
