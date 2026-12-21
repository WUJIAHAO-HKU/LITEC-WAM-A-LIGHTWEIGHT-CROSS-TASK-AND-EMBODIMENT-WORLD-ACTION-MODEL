#!/usr/bin/env python3
"""Test rank 4 PickAndLift routing on seed 82."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial

trial.RANK = 4
trial.base.OUT = trial.base.ROOT / "results/phase362_rlbench_pick_rank4_seed82"
trial.base.PORT_BASE = 19221
trial.base.DISPLAY_BASE = 2371

if __name__ == "__main__":
    trial.base.main()
