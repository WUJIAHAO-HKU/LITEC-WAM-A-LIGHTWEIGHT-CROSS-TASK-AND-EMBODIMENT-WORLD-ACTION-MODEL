#!/usr/bin/env python3
"""Collect action-identical Plug terminal RGB-D diagnostics on heldout failures."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase294_plug_insertion_search_v3_full10 as v3  # noqa: E402


v3.base.OUT = ROOT / "results/phase326_rlbench_plug_terminal_rgbd_diagnostics_failures"
v3.base.SEEDS = (730080, 730085, 730086, 730087, 730088, 730089)
v3.base.PARALLEL = 6
v3.base.PORT_BASE = 18910
v3.base.DISPLAY_BASE = 2060
_insertion_policy_command = v3.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _insertion_policy_command(task, port)
    command += ["--trajectory-route-plug-terminal-rgbd-diagnostics"]
    return command


v3.base.policy_command = policy_command


if __name__ == "__main__":
    v3.base.main()
