#!/usr/bin/env python3
"""Test rank-4 UnplugCharger routing on the infrastructure-hard seed83."""

from __future__ import annotations

import run_phase399_unplug_rank1_seed83 as trial


trial.RANK = 4
trial.base.OUT = trial.base.ROOT / "results/phase402_rlbench_unplug_rank4_seed83"
trial.base.PORT_BASE = 19473
trial.base.DISPLAY_BASE = 2603


if __name__ == "__main__":
    trial.base.main()
