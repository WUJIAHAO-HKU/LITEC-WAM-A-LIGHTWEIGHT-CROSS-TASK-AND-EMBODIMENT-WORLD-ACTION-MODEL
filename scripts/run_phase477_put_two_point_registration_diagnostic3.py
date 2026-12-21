#!/usr/bin/env python3
"""Three-seed post-grasp two-point rigid-registration diagnostic."""

from __future__ import annotations

import run_phase474_put_high_carry_memory_diagnostic3 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase477_rlbench_put_two_point_registration_diagnostic3"
runner.PORT_BASE = 20580
runner.DISPLAY_BASE = 3680


if __name__ == "__main__":
    runner.main()
