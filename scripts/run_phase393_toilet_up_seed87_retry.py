#!/usr/bin/env python3
"""Repeat the sole non-success from the ToiletSeatUp top-3 chain."""

from __future__ import annotations

import run_phase360_toilet_up_rank2_chain_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase393_rlbench_toilet_up_seed87_retry"
trial.base.SEEDS = (730087,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = 19451
trial.base.DISPLAY_BASE = 2581


if __name__ == "__main__":
    trial.base.main()
