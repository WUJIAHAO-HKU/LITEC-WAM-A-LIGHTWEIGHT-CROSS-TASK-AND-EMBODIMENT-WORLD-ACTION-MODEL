#!/usr/bin/env python3
"""Test rank 6 PickAndLift routing on seed 82."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial

trial.RANK = 6
trial.base.OUT = trial.base.ROOT / "results/phase364_rlbench_pick_rank6_seed82"
trial.base.PORT_BASE = 19223
trial.base.DISPLAY_BASE = 2373

if __name__ == "__main__":
    trial.base.main()
