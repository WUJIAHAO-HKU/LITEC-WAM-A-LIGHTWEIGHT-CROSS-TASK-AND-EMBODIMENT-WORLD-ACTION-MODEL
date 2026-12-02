#!/usr/bin/env python3
"""Regression gate for Slide completion: preserve success and reject detached cases."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase256_slide_rgbd_trainheldout as slide  # noqa: E402


slide.OUT = ROOT / "results/phase331_rlbench_slide_observed_pull_completion_regression_80_86_87"
slide.SEEDS = (730080, 730086, 730087)
slide.PARALLEL = 3
slide.PORT_BASE = 18950
slide.DISPLAY_BASE = 2100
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
