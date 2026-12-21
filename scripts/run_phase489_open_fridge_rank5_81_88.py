#!/usr/bin/env python3
"""Direct rank-5 OpenFridge probe for the two planning-singular seeds."""

from __future__ import annotations

import run_phase405_open_fridge_rank5_successes as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase489_rlbench_open_fridge_rank5_81_88"
trial.trial.base.SEEDS = (730081, 730088)
trial.trial.base.PARALLEL = 2
trial.trial.base.PORT_BASE = 20920
trial.trial.base.DISPLAY_BASE = 4020


if __name__ == "__main__":
    trial.trial.base.main()
