#!/usr/bin/env python3
"""Test rank-9 PickAndLift routing on the sole heldout failure."""

from __future__ import annotations

import run_phase361_pick_rank3_seed82 as trial


trial.RANK = 9
trial.base.OUT = trial.base.ROOT / "results/phase396_rlbench_pick_rank9_seed82"
trial.base.PORT_BASE = 19454
trial.base.DISPLAY_BASE = 2584


if __name__ == "__main__":
    trial.base.main()
