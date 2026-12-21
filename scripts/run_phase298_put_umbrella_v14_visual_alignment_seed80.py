#!/usr/bin/env python3
"""Diagnose PutUmbrella v14 visual release alignment on held-out seed 730080."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase295_put_umbrella_v13_object_debug_seed80 as base  # noqa: E402


base.base.OUT = ROOT / "results/phase298_rlbench_put_umbrella_v14_visual_alignment_seed80"
base.base.PORT_BASE = 18540
base.base.DISPLAY_BASE = 1760
_v13_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v13_policy_command(task, port)
    command += ["--trajectory-route-put-release-visual-alignment"]
    return command


base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.main()
