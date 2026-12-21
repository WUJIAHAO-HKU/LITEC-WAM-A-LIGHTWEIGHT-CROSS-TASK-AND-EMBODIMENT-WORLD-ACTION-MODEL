#!/usr/bin/env python3
"""PlugCharger 2-D seating search with two complete bounded scan cycles."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase499_plug_wiggle2d_full10 as phase499  # noqa: E402


base = phase499.base
base.OUT = ROOT / "results/phase500_rlbench_plug_wiggle2d_dwell18_full10"
base.PARALLEL = 5
base.PORT_BASE = 22600
base.DISPLAY_BASE = 4550
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-plug-insertion-dwell-steps", "18",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
