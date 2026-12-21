#!/usr/bin/env python3
"""Diagnose PutUmbrella v16 RGB-D height-only release on seed 730080."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase295_put_umbrella_v13_object_debug_seed80 as base  # noqa: E402


base.base.OUT = ROOT / "results/phase301_rlbench_put_umbrella_v16_visual_height_only_seed80"
base.base.PORT_BASE = 18570
base.base.DISPLAY_BASE = 1790
_v13_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v13_policy_command(task, port)
    command += ["--trajectory-route-put-release-visual-height-only"]
    return command


base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.main()
