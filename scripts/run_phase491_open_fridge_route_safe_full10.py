#!/usr/bin/env python3
"""Full OpenFridge regression with train-route-gated safe recovery topology."""

from __future__ import annotations

import run_phase408_open_fridge_rank2_rank5_full10 as trial


base = trial.trial.trial.base
base.OUT = base.ROOT / "results/phase491_rlbench_open_fridge_route_safe_full10"
base.PARALLEL = 5
base.PORT_BASE = 20960
base.DISPLAY_BASE = 4060
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-open-fridge-base-only-route-indices", "54",
        "--trajectory-route-open-fridge-rank4-initial-route-indices", "21",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
