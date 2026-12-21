#!/usr/bin/env python3
"""Seed81 carry-tip correction diagnostic under the stable 12 mm route."""

from __future__ import annotations

import run_phase445_put_route_geometry_tight_release as base


runner = base.base.base.base.base
runner.OUT = runner.ROOT / "results/phase447_rlbench_put_carry_tip_diagnostic_seed81"
runner.SEEDS = (730081,)
runner.PARALLEL = 1
runner.PORT_BASE = 20020
runner.DISPLAY_BASE = 3020


if __name__ == "__main__":
    runner.main()
