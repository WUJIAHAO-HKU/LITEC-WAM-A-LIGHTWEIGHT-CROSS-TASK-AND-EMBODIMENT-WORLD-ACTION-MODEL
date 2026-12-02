#!/usr/bin/env python3
"""Test third-ranked train-only OpenFridge route on three fixed failures."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase343_rlbench_open_fridge_rank2_smoke3"
base.SEEDS = (730082, 730085, 730087)
base.PARALLEL = 3
base.PORT_BASE = 19050
base.DISPLAY_BASE = 2200
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += ["--trajectory-route-rank", "2"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
