#!/usr/bin/env python3
"""Effective 24 mm guarded Put residuals on selection seeds."""

from __future__ import annotations

import sys

import launch_phase1232_rlbench_put_selection_xy_grid as base


L = 0.024
base.OFFSETS = (
    (L, 0.0), (-L, 0.0), (0.0, L), (0.0, -L),
    (L, L), (L, -L), (-L, L), (-L, -L),
)


if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv.extend([
            "--out",
            "/root/blockdata/SparseRoute-WAM-Paper/results/phase1234_rlbench_put_effective_xy24_grid",
        ])
    base.main()
