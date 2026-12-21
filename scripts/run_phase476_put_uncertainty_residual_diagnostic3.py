#!/usr/bin/env python3
"""Three-seed uncertainty-gated carry residual diagnostic."""

from __future__ import annotations

import run_phase474_put_high_carry_memory_diagnostic3 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase476_rlbench_put_uncertainty_residual_diagnostic3"
runner.PORT_BASE = 20560
runner.DISPLAY_BASE = 3660


if __name__ == "__main__":
    runner.main()
