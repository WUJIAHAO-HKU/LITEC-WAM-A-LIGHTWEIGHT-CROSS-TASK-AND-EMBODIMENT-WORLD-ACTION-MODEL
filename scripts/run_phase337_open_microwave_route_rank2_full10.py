#!/usr/bin/env python3
"""Full held-out-train gate for the third-ranked OpenMicrowave route."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase245_champion6_trainheldout as base  # noqa: E402


base.OUT = ROOT / "results/phase337_rlbench_open_microwave_route_rank2_full10"
base.TASKS = ("open_microwave",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 19010
base.DISPLAY_BASE = 2160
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
