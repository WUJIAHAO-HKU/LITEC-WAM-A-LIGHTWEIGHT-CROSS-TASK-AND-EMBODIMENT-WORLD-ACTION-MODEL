#!/usr/bin/env python3
"""Diagnose PutUmbrella v17 height-only alignment plus unload lift on seed 730080."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase295_put_umbrella_v13_object_debug_seed80 as base  # noqa: E402


base.base.OUT = ROOT / "results/phase302_rlbench_put_umbrella_v17_unload_drop_seed80"
base.base.PORT_BASE = 18580
base.base.DISPLAY_BASE = 1800
_v13_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v13_policy_command(task, port)
    command += [
        "--trajectory-route-put-release-visual-height-only",
        "--trajectory-route-put-release-unload-lift", "0.012",
    ]
    return command


base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.main()
