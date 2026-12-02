#!/usr/bin/env python3
"""Strict train-heldout full evaluation for finite-safe plug search v3."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase294_rlbench_plug_insertion_search_v3_full10"
base.TASKS = ("plug_charger_in_power_supply",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 18400
base.DISPLAY_BASE = 1690

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-contact-dwells",
        "--trajectory-route-plug-insertion-search",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
