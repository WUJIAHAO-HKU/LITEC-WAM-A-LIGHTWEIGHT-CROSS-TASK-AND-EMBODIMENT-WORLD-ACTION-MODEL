#!/usr/bin/env python3
"""Evaluate direct rank-2 SlideCabinet routing on all train-heldout seeds."""

from __future__ import annotations

import run_phase369_slide_rank1_seed84 as trial


trial.RANK = 2
trial.base.OUT = trial.base.ROOT / "results/phase372_rlbench_slide_rank2_full10"
trial.base.SEEDS = tuple(range(730080, 730090))
trial.base.PARALLEL = 5
trial.base.PORT_BASE = 19300
trial.base.DISPLAY_BASE = 2430


if __name__ == "__main__":
    trial.base.main()
