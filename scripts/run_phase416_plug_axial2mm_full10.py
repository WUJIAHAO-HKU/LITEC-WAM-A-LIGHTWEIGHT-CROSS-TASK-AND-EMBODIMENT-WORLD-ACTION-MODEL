#!/usr/bin/env python3
"""Full ten-seed regression for the route-relative 2 mm plug extension."""

from __future__ import annotations

import run_phase415_plug_axial2mm_failures as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase416_rlbench_plug_axial2mm_full10"
trial.trial.base.SEEDS = tuple(range(730080, 730090))
trial.trial.base.PARALLEL = 3
trial.trial.base.PORT_BASE = 19620
trial.trial.base.DISPLAY_BASE = 2760


if __name__ == "__main__":
    trial.trial.base.main()
