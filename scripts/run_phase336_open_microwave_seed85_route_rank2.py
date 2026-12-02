#!/usr/bin/env python3
"""Strict seed85 gate for the third-ranked train-only OpenMicrowave route."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase336_rlbench_open_microwave_seed85_route_rank2"
base.TASKS = ("open_microwave",)
base.SEEDS = (730085,)
base.PARALLEL = 1
base.PORT_BASE = 19001
base.DISPLAY_BASE = 2151
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-rank", "2",
        "--trajectory-route-open-microwave-alignment",
        "--trajectory-route-open-microwave-original-route-retry",
        "--trajectory-route-open-microwave-outcome-diagnostics",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
