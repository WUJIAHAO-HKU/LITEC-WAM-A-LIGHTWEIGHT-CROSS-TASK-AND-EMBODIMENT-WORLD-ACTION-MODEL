#!/usr/bin/env python3
"""Strict train-heldout full evaluation for OpenBox RGB-D contact alignment."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase290_rlbench_open_box_rgbd_alignment_full10"
base.TASKS = ("open_box",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 18310
base.DISPLAY_BASE = 1650

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command.append("--trajectory-route-open-box-alignment")
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
