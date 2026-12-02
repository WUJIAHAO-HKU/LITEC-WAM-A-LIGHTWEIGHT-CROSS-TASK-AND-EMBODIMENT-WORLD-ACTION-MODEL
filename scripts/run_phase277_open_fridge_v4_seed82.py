#!/usr/bin/env python3
"""Strict train-heldout smoke test for OpenFridge front-to-wrist alignment v4."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase270_open_fridge_v3_seed80 as base  # noqa: E402


base.OUT = ROOT / "results/phase277_rlbench_open_fridge_v4_seed82"
base.SEED = 730082
base.PORT_BASE = 18220
base.DISPLAY_BASE = 1569

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command.append("--trajectory-route-open-fridge-front-coarse-alignment")
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
