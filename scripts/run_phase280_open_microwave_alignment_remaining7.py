#!/usr/bin/env python3
"""Complete remaining strict train-heldout seeds for OpenMicrowave alignment."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase280_rlbench_open_microwave_alignment_remaining7"
base.TASKS = ("open_microwave",)
base.SEEDS = (730080, 730081, 730084, 730086, 730087, 730088, 730089)
base.PARALLEL = 7
base.PORT_BASE = 18250
base.DISPLAY_BASE = 1574

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command.append("--trajectory-route-open-microwave-alignment")
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
