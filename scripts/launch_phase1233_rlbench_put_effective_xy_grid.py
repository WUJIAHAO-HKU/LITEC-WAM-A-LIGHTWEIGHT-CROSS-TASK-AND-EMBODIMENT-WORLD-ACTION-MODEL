#!/usr/bin/env python3
"""Effective guarded terminal-residual grid on Put selection seeds 65--71."""

from __future__ import annotations

import sys

import launch_phase1232_rlbench_put_selection_xy_grid as base


S = 0.012
L = 0.024
base.OFFSETS = (
    (S, 0.0), (-S, 0.0), (0.0, S), (0.0, -S),
    (S, S), (S, -S), (-S, S), (-S, -S),
    (L, 0.0), (-L, 0.0), (0.0, L), (0.0, -L),
    (L, L), (L, -L), (-L, L), (-L, -L),
)


if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv.extend([
            "--out",
            "/root/blockdata/SparseRoute-WAM-Paper/results/phase1233_rlbench_put_effective_xy_grid",
        ])
    base.main()
