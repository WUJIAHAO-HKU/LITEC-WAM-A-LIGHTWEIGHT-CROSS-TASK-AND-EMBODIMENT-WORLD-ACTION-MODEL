#!/usr/bin/env python3
"""Test rank-2 UnplugCharger routing on the infrastructure-hard seed83."""

from __future__ import annotations

import run_phase399_unplug_rank1_seed83 as trial


trial.RANK = 2
trial.base.OUT = trial.base.ROOT / "results/phase400_rlbench_unplug_rank2_seed83"
trial.base.PORT_BASE = 19471
trial.base.DISPLAY_BASE = 2601


if __name__ == "__main__":
    trial.base.main()
