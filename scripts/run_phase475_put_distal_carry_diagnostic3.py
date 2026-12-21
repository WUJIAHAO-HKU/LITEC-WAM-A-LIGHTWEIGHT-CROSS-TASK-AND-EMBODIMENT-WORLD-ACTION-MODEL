#!/usr/bin/env python3
"""Three-seed distal-tail wrist RGB-D carry-memory diagnostic."""

from __future__ import annotations

import run_phase474_put_high_carry_memory_diagnostic3 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase475_rlbench_put_distal_carry_diagnostic3"
runner.PORT_BASE = 20540
runner.DISPLAY_BASE = 3640


if __name__ == "__main__":
    runner.main()
