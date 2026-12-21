#!/usr/bin/env python3
"""Regression-test close-microwave top-3 fallback on all heldout seeds."""

from __future__ import annotations

import run_phase375_close_microwave_top3_chain_failures as trial


trial.base.OUT = trial.base.ROOT / "results/phase376_rlbench_close_microwave_top3_chain_full10"
trial.base.SEEDS = tuple(range(730080, 730090))
trial.base.PARALLEL = 5
trial.base.PORT_BASE = 19350
trial.base.DISPLAY_BASE = 2480


if __name__ == "__main__":
    trial.base.main()
