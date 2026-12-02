#!/usr/bin/env python3
"""Train-heldout PlugCharger regression with a 1.5 mm seating wiggle."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase487_plug_route47_seating_full10 as phase487  # noqa: E402


base = phase487.trial.base
base.OUT = ROOT / "results/phase497_rlbench_plug_wiggle15_full10"
base.PARALLEL = 5
base.PORT_BASE = 22300
base.DISPLAY_BASE = 4400
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-plug-insertion-wiggle", "0.0015",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
