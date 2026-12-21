#!/usr/bin/env python3
"""Test rank-8 PickAndLift routing on the sole heldout failure."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial


trial.RANK = 8
trial.base.OUT = trial.base.ROOT / "results/phase395_rlbench_pick_rank8_seed82"
trial.base.PORT_BASE = 19453
trial.base.DISPLAY_BASE = 2583


if __name__ == "__main__":
    trial.base.main()
