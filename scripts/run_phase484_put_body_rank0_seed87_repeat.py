#!/usr/bin/env python3
"""Independent repeat of the historically marginal rank-0 seed 730087."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase484_rlbench_put_body_rank0_seed87_repeat"
runner.SEEDS = (730087,)
runner.PARALLEL = 1
runner.PORT_BASE = 20760
runner.DISPLAY_BASE = 3860


if __name__ == "__main__":
    runner.main()
