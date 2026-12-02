#!/usr/bin/env python3
"""Test rank-5-first bounded OpenFridge fallback on heldout failures."""

from __future__ import annotations

import run_phase391_open_fridge_rank5_fallback_failures as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase407_rlbench_open_fridge_rank5_first_failures"
trial.trial.base.PORT_BASE = 19520
trial.trial.base.DISPLAY_BASE = 2650


if __name__ == "__main__":
    trial.trial.base.main()
