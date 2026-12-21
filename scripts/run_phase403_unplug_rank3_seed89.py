#!/usr/bin/env python3
"""Regression-check rank-3 UnplugCharger routing on low-distance seed89."""

from __future__ import annotations

import run_phase399_unplug_rank1_seed83 as trial


trial.RANK = 3
trial.base.OUT = trial.base.ROOT / "results/phase403_rlbench_unplug_rank3_seed89"
trial.base.SEEDS = (730089,)
trial.base.PORT_BASE = 19480
trial.base.DISPLAY_BASE = 2610


if __name__ == "__main__":
    trial.base.main()
