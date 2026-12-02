#!/usr/bin/env python3
"""Test rank-8 SlideCabinet routing on heldout seed88."""

from __future__ import annotations

import run_phase369_slide_rank1_seed84 as trial


trial.RANK = 8
trial.base.OUT = trial.base.ROOT / "results/phase390_rlbench_slide_rank8_seed88"
trial.base.SEEDS = (730088,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = 19431
trial.base.DISPLAY_BASE = 2561


if __name__ == "__main__":
    trial.base.main()
