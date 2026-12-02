#!/usr/bin/env python3
"""Regression-test close-microwave top-5 fallback on all heldout seeds."""

from __future__ import annotations

import run_phase381_close_microwave_top5_chain_failures as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase382_rlbench_close_microwave_top5_chain_full10"
trial.trial.base.SEEDS = tuple(range(730080, 730090))
trial.trial.base.PARALLEL = 5
trial.trial.base.PORT_BASE = 19390
trial.trial.base.DISPLAY_BASE = 2520


if __name__ == "__main__":
    trial.trial.base.main()
