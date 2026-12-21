#!/usr/bin/env python3
"""Strict train-heldout smoke test for RGB-D normal plug search v4."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase292_rlbench_plug_insertion_search_v4_smoke3"
base.TASKS = ("plug_charger_in_power_supply",)
base.SEEDS = (730080, 730082, 730087)
base.PARALLEL = 3
base.PORT_BASE = 18360
base.DISPLAY_BASE = 1670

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
