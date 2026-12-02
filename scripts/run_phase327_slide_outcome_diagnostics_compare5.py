#!/usr/bin/env python3
"""Collect action-identical SlideCabinet outcome diagnostics on five heldout seeds."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase256_slide_rgbd_trainheldout as slide  # noqa: E402


slide.OUT = ROOT / "results/phase327_rlbench_slide_outcome_diagnostics_compare5"
slide.SEEDS = (730080, 730081, 730083, 730086, 730087)
slide.PARALLEL = 5
slide.PORT_BASE = 18920
slide.DISPLAY_BASE = 2070
_aligned_policy_command = slide.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _aligned_policy_command(task, port)
    command += ["--trajectory-route-slide-outcome-diagnostics"]
    return command


slide.policy_command = policy_command


if __name__ == "__main__":
    slide.main()
