#!/usr/bin/env python3
"""Test the bounded 20 mm PutUmbrella contact-unload lift on seed 730080."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase295_put_umbrella_v13_object_debug_seed80 as base  # noqa: E402


base.base.OUT = ROOT / "results/phase303_rlbench_put_umbrella_v17_unload_drop20mm_seed80"
base.base.PORT_BASE = 18590
base.base.DISPLAY_BASE = 1810
_v13_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v13_policy_command(task, port)
    command += [
        "--trajectory-route-put-release-visual-height-only",
        "--trajectory-route-put-release-unload-lift", "0.020",
    ]
    return command


base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.main()
