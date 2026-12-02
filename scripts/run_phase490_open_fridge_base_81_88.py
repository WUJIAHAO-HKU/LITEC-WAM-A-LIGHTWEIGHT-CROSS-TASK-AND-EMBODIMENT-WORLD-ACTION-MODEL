#!/usr/bin/env python3
"""Base OpenFridge route probe for the two multi-stage planning-singular seeds."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase490_rlbench_open_fridge_base_81_88"
base.SEEDS = (730081, 730088)
base.PARALLEL = 2
base.PORT_BASE = 20940
base.DISPLAY_BASE = 4040


if __name__ == "__main__":
    base.main()
