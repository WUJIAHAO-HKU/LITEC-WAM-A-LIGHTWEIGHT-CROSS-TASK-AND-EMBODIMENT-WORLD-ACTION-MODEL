#!/usr/bin/env python3
"""Test fourth-ranked train-only OpenFridge route on three fixed failures."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase344_rlbench_open_fridge_rank3_smoke3"
base.SEEDS = (730082, 730085, 730087)
base.PARALLEL = 3
base.PORT_BASE = 19060
base.DISPLAY_BASE = 2210
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += ["--trajectory-route-rank", "3"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
