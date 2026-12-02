#!/usr/bin/env python3
"""Measure rank-5 OpenFridge distance and regression on prior successes."""

from __future__ import annotations

import run_phase347_open_fridge_rank2_fallback_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase405_rlbench_open_fridge_rank5_successes"
trial.base.SEEDS = (730080, 730082, 730084, 730086)
trial.base.PARALLEL = 4
trial.base.PORT_BASE = 19500
trial.base.DISPLAY_BASE = 2630
_fallback_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _fallback_policy_command(task, port) + ["--trajectory-route-rank", "5"]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
