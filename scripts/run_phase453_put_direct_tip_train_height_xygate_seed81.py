#!/usr/bin/env python3
"""Seed81 train-height direct-tip test with noise-aware XY transition."""

from __future__ import annotations

import run_phase452_put_direct_tip_train_height_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase453_rlbench_put_direct_tip_train_height_xygate_seed81"
debug.PORT_BASE = 20140
debug.DISPLAY_BASE = 3140


if __name__ == "__main__":
    debug.main()
