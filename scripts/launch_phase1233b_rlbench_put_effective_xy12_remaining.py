#!/usr/bin/env python3
"""Remaining effective 12 mm guarded Put residuals on selection seeds."""

from __future__ import annotations

import sys

import launch_phase1232_rlbench_put_selection_xy_grid as base


S = 0.012
base.OFFSETS = (
    (0.0, S), (0.0, -S),
    (S, S), (S, -S), (-S, S), (-S, -S),
)


if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv.extend([
            "--out",
            "/root/blockdata/SparseRoute-WAM-Paper/results/phase1233b_rlbench_put_effective_xy12_remaining",
        ])
    base.main()
