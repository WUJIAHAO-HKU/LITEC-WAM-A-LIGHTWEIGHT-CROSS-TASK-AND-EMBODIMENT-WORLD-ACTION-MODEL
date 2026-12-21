#!/usr/bin/env python3
"""Repeat PutUmbrella v23 gate diagnostics on fixed seed 730080."""

from __future__ import annotations

import run_phase312_put_umbrella_v23_gate_diagnostics_seed80 as base


base.base.base.OUT = base.ROOT / "results/phase313_rlbench_put_umbrella_v23_gate_diagnostics_seed80_repeat"
base.base.base.PORT_BASE = 18810
base.base.base.DISPLAY_BASE = 1950


if __name__ == "__main__":
    base.base.base.main()
