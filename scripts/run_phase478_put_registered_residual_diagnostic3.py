#!/usr/bin/env python3
"""Three-seed registered-axis uncertainty residual diagnostic."""

from __future__ import annotations

import run_phase474_put_high_carry_memory_diagnostic3 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase478_rlbench_put_registered_residual_diagnostic3"
runner.PORT_BASE = 20600
runner.DISPLAY_BASE = 3700


if __name__ == "__main__":
    runner.main()
