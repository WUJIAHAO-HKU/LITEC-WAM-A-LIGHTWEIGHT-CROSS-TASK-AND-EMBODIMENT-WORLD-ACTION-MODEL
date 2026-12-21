#!/usr/bin/env python3
"""Test rank-5 OpenFridge start on the six heldout non-successes."""

from __future__ import annotations

import run_phase347_open_fridge_rank2_fallback_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase388_rlbench_open_fridge_rank5_failures"
trial.base.SEEDS = (730081, 730083, 730085, 730087, 730088, 730089)
trial.base.PARALLEL = 6
trial.base.PORT_BASE = 19420
trial.base.DISPLAY_BASE = 2550
_fallback_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _fallback_policy_command(task, port) + ["--trajectory-route-rank", "5"]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
