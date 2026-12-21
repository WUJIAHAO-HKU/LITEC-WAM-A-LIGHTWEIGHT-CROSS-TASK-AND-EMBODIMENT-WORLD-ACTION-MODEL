#!/usr/bin/env python3
"""Strict train-heldout smoke test for OpenFridge last-open-frame alignment v6."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase270_open_fridge_v3_seed80 as base  # noqa: E402


base.OUT = ROOT / "results/phase285_rlbench_open_fridge_v6_seed82"
base.SEED = 730082
base.PORT_BASE = 18310
base.DISPLAY_BASE = 1589

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command.append("--trajectory-route-open-fridge-front-coarse-alignment")
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
