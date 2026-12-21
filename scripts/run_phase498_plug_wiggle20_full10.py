#!/usr/bin/env python3
"""Train-heldout PlugCharger regression with a 2.0 mm seating wiggle."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase487_plug_route47_seating_full10 as phase487  # noqa: E402


base = phase487.trial.base
base.OUT = ROOT / "results/phase498_rlbench_plug_wiggle20_full10"
base.PARALLEL = 5
base.PORT_BASE = 22400
base.DISPLAY_BASE = 4450
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-plug-insertion-wiggle", "0.0020",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
