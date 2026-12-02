#!/usr/bin/env python3
"""Ten-seed body-route evaluation with stable carry-tip endpoint priority."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase470_rlbench_put_carry_priority_body_route_trainheldout10"
runner.PORT_BASE = 20440
runner.DISPLAY_BASE = 3540


if __name__ == "__main__":
    runner.main()
