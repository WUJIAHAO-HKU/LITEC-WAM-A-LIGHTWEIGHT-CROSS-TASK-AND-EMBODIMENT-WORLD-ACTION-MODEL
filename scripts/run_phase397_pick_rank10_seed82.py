#!/usr/bin/env python3
"""Test rank-10 PickAndLift routing on the sole heldout failure."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial


trial.RANK = 10
trial.base.OUT = trial.base.ROOT / "results/phase397_rlbench_pick_rank10_seed82"
trial.base.PORT_BASE = 19455
trial.base.DISPLAY_BASE = 2585


if __name__ == "__main__":
    trial.base.main()
