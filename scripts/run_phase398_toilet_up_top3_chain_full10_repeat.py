#!/usr/bin/env python3
"""Repeat the ToiletSeatUp top-3 full heldout map after seed87 recovery."""

from __future__ import annotations

import run_phase360_toilet_up_rank2_chain_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase398_rlbench_toilet_up_top3_chain_full10_repeat"
trial.base.PORT_BASE = 19460
trial.base.DISPLAY_BASE = 2590


if __name__ == "__main__":
    trial.base.main()
