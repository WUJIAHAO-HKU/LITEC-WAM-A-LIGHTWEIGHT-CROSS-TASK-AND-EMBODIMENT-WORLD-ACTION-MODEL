#!/usr/bin/env python3
"""Test near-tie rank-5 start plus bounded fallbacks on OpenFridge failures."""

from __future__ import annotations

import run_phase391_open_fridge_rank5_fallback_failures as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase406_rlbench_open_fridge_neartie_rank5_failures"
trial.trial.base.PORT_BASE = 19510
trial.trial.base.DISPLAY_BASE = 2640
_fallback_policy_command = trial.trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _fallback_policy_command(task, port) + [
        "--trajectory-route-open-fridge-rank5-near-tie-margin", "0.015",
    ]


trial.trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.trial.base.main()
