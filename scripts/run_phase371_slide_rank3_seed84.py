#!/usr/bin/env python3
"""Test rank-3 SlideCabinet routing on seed84."""

from __future__ import annotations

import run_phase369_slide_rank1_seed84 as trial

trial.RANK = 3
trial.base.OUT = trial.base.ROOT / "results/phase371_rlbench_slide_rank3_seed84"
trial.base.PORT_BASE = 19272
trial.base.DISPLAY_BASE = 2422

if __name__ == "__main__":
    trial.base.main()
