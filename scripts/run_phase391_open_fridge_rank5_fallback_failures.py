#!/usr/bin/env python3
"""Test bounded rank-5 fallback on the six OpenFridge non-successes."""

from __future__ import annotations

import run_phase347_open_fridge_rank2_fallback_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase391_rlbench_open_fridge_rank5_fallback_failures"
trial.base.SEEDS = (730081, 730083, 730085, 730087, 730088, 730089)
trial.base.PARALLEL = 6
trial.base.PORT_BASE = 19440
trial.base.DISPLAY_BASE = 2570
_rank2_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _rank2_policy_command(task, port) + [
        "--trajectory-route-open-fridge-rank5-fallback",
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
