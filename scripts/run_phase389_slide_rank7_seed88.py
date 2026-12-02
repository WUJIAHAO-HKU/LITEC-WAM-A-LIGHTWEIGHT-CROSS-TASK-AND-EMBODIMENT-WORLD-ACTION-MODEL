#!/usr/bin/env python3
"""Test rank-7 SlideCabinet routing on heldout seed88."""

from __future__ import annotations

import run_phase369_slide_rank1_seed84 as trial


trial.RANK = 7
trial.base.OUT = trial.base.ROOT / "results/phase389_rlbench_slide_rank7_seed88"
trial.base.SEEDS = (730088,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = 19430
trial.base.DISPLAY_BASE = 2560


if __name__ == "__main__":
    trial.base.main()
