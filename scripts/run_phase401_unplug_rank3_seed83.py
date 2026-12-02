#!/usr/bin/env python3
"""Test rank-3 UnplugCharger routing on the infrastructure-hard seed83."""

from __future__ import annotations

import run_phase399_unplug_rank1_seed83 as trial


trial.RANK = 3
trial.base.OUT = trial.base.ROOT / "results/phase401_rlbench_unplug_rank3_seed83"
trial.base.PORT_BASE = 19472
trial.base.DISPLAY_BASE = 2602


if __name__ == "__main__":
    trial.base.main()
