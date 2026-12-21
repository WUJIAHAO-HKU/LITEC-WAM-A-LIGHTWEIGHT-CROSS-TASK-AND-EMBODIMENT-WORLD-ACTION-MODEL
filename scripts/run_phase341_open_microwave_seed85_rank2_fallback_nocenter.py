#!/usr/bin/env python3
"""Recheck seed85 fallback with the normal no-coarse-center path."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase341_rlbench_open_microwave_seed85_rank2_fallback_nocenter"
base.TASKS = ("open_microwave",)
base.SEEDS = (730085,)
base.PARALLEL = 1
base.PORT_BASE = 19031
base.DISPLAY_BASE = 2181
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-open-microwave-alignment",
        "--trajectory-route-open-microwave-original-route-retry",
        "--trajectory-route-open-microwave-outcome-diagnostics",
        "--trajectory-route-open-microwave-rank2-fallback",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
