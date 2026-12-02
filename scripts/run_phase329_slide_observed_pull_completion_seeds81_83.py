#!/usr/bin/env python3
"""Smoke-test observed Slide pull completion on attached-short heldout seeds."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase256_slide_rgbd_trainheldout as slide  # noqa: E402


slide.OUT = ROOT / "results/phase329_rlbench_slide_observed_pull_completion_81_83"
slide.SEEDS = (730081, 730083)
slide.PARALLEL = 2
slide.PORT_BASE = 18930
slide.DISPLAY_BASE = 2080
_aligned_policy_command = slide.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _aligned_policy_command(task, port)
    command += [
        "--trajectory-route-slide-outcome-diagnostics",
        "--trajectory-route-slide-observed-pull-completion",
    ]
    return command


slide.policy_command = policy_command


if __name__ == "__main__":
    slide.main()
