#!/usr/bin/env python3
"""Test rank 5 PickAndLift routing on seed 82."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial

trial.RANK = 5
trial.base.OUT = trial.base.ROOT / "results/phase363_rlbench_pick_rank5_seed82"
trial.base.PORT_BASE = 19222
trial.base.DISPLAY_BASE = 2372

if __name__ == "__main__":
    trial.base.main()
