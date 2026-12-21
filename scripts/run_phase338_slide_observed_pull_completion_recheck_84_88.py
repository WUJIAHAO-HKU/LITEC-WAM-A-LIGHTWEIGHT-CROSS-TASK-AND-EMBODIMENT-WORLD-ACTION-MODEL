#!/usr/bin/env python3
"""Low-concurrency recheck of Slide seeds destabilized by the 10-way stress run."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase256_slide_rgbd_trainheldout as slide  # noqa: E402


slide.OUT = ROOT / "results/phase338_rlbench_slide_observed_pull_completion_recheck_84_88"
slide.SEEDS = (730084, 730088)
slide.PARALLEL = 2
slide.PORT_BASE = 19020
slide.DISPLAY_BASE = 2170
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
