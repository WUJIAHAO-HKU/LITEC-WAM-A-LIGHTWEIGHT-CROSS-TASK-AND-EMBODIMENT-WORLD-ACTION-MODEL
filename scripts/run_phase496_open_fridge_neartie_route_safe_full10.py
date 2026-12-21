#!/usr/bin/env python3
"""OpenFridge near-tie policy with route-21 and route-54 safety gates."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase488_open_fridge_neartie_rank5_full10 as phase488  # noqa: E402


base = phase488.trial.trial.trial.base
base.OUT = ROOT / "results/phase496_rlbench_open_fridge_neartie_route_safe_full10"
base.PARALLEL = 5
base.PORT_BASE = 22200
base.DISPLAY_BASE = 4350
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-open-fridge-base-only-route-indices", "54",
        "--trajectory-route-open-fridge-rank4-initial-route-indices", "21",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
