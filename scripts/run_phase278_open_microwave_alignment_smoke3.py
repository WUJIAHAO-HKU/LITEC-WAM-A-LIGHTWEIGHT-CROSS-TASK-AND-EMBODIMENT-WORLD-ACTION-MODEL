#!/usr/bin/env python3
"""Strict train-heldout smoke test for OpenMicrowave RGB-D alignment."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase278_rlbench_open_microwave_alignment_smoke3"
base.TASKS = ("open_microwave",)
base.SEEDS = (730082, 730083, 730085)
base.PARALLEL = 3
base.PORT_BASE = 18230
base.DISPLAY_BASE = 1570

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command.append("--trajectory-route-open-microwave-alignment")
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
