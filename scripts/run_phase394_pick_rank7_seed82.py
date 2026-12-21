#!/usr/bin/env python3
"""Test rank-7 PickAndLift routing on the sole heldout failure."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial


trial.RANK = 7
trial.base.OUT = trial.base.ROOT / "results/phase394_rlbench_pick_rank7_seed82"
trial.base.PORT_BASE = 19452
trial.base.DISPLAY_BASE = 2582


if __name__ == "__main__":
    trial.base.main()
