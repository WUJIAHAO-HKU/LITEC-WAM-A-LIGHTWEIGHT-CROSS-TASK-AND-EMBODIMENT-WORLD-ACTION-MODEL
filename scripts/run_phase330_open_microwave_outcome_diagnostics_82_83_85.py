#!/usr/bin/env python3
"""Action-identical OpenMicrowave diagnostics on two successes and the sole failure."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase330_rlbench_open_microwave_outcome_diagnostics_82_83_85"
base.TASKS = ("open_microwave",)
base.SEEDS = (730082, 730083, 730085)
base.PARALLEL = 3
base.PORT_BASE = 18940
base.DISPLAY_BASE = 2090

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-open-microwave-alignment",
        "--trajectory-route-open-microwave-original-route-retry",
        "--trajectory-route-open-microwave-outcome-diagnostics",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
