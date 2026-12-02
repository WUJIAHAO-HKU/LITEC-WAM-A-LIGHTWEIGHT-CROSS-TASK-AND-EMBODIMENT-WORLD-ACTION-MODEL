#!/usr/bin/env python3
"""Full train-heldout OpenFridge regression with observable near-tie rank-5 start."""

from __future__ import annotations

import run_phase408_open_fridge_rank2_rank5_full10 as trial


trial.trial.trial.base.OUT = (
    trial.trial.trial.base.ROOT
    / "results/phase488_rlbench_open_fridge_neartie_rank5_full10"
)
trial.trial.trial.base.PARALLEL = 5
trial.trial.trial.base.PORT_BASE = 20900
trial.trial.trial.base.DISPLAY_BASE = 4000
parent_policy_command = trial.trial.trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-open-fridge-rank5-near-tie-margin", "0.015",
    ]


trial.trial.trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.trial.trial.base.main()
