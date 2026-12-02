#!/usr/bin/env python3
"""Full strict train-heldout gate for OpenMicrowave rank-2 fallback."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase342_rlbench_open_microwave_rank2_fallback_full10"
base.TASKS = ("open_microwave",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 19040
base.DISPLAY_BASE = 2190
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
