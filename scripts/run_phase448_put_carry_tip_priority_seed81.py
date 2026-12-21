#!/usr/bin/env python3
"""Seed81 test of robust carry-tip XY priority with visual Z alignment."""

from __future__ import annotations

import run_phase445_put_route_geometry_tight_release as base


runner = base.base.base.base.base
runner.OUT = runner.ROOT / "results/phase448_rlbench_put_carry_tip_priority_seed81"
runner.SEEDS = (730081,)
runner.PARALLEL = 1
runner.PORT_BASE = 20040
runner.DISPLAY_BASE = 3040


if __name__ == "__main__":
    runner.main()
