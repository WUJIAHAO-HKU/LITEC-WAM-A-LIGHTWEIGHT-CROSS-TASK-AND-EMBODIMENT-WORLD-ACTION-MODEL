#!/usr/bin/env python3
"""Regression-test OpenFridge stage, rank-2, then rank-5 fallback on all seeds."""

from __future__ import annotations

import run_phase391_open_fridge_rank5_fallback_failures as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase408_rlbench_open_fridge_rank2_rank5_full10"
trial.trial.base.SEEDS = tuple(range(730080, 730090))
trial.trial.base.PARALLEL = 3
trial.trial.base.PORT_BASE = 19530
trial.trial.base.DISPLAY_BASE = 2660


if __name__ == "__main__":
    trial.trial.base.main()
