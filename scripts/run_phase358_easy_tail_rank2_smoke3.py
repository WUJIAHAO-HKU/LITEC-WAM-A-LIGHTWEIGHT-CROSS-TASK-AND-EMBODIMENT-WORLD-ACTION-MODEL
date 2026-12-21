#!/usr/bin/env python3
"""Test third-ranked routes on the three remaining easy-tail failures."""

from __future__ import annotations

import run_phase357_easy_tail_rank1_smoke3 as trial


trial.OUT = trial.base.ROOT / "results/phase358_rlbench_easy_tail_rank2_smoke3"
trial.RANK = 2
trial.base.OUT = trial.OUT
trial.base.PORT_BASE = 19190
trial.base.DISPLAY_BASE = 2340


if __name__ == "__main__":
    trial.main()
