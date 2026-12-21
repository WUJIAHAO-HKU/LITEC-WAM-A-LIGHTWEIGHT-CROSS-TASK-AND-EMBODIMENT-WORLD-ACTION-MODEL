#!/usr/bin/env python3
"""Test rank-2 SlideCabinet routing on seed84."""

from __future__ import annotations

import run_phase369_slide_rank1_seed84 as trial

trial.RANK = 2
trial.base.OUT = trial.base.ROOT / "results/phase370_rlbench_slide_rank2_seed84"
trial.base.PORT_BASE = 19271
trial.base.DISPLAY_BASE = 2421

if __name__ == "__main__":
    trial.base.main()
