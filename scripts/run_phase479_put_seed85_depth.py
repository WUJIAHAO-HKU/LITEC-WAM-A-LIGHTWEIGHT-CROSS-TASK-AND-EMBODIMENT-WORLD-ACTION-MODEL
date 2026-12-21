#!/usr/bin/env python3
"""Seed85 two-point registration with uncertainty-gated insertion depth."""

from __future__ import annotations

import run_phase478_put_registered_residual_diagnostic3 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase479_rlbench_put_seed85_depth"
runner.SEEDS = (730085,)
runner.PARALLEL = 1
runner.PORT_BASE = 20620
runner.DISPLAY_BASE = 3720


if __name__ == "__main__":
    runner.main()
