#!/usr/bin/env python3
"""Diagnose PutUmbrella v15 RGB-D release pose on held-out seed 730080."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase298_put_umbrella_v14_visual_alignment_seed80 as base  # noqa: E402


base.base.base.OUT = ROOT / "results/phase299_rlbench_put_umbrella_v15_visual_height_seed80"
base.base.base.PORT_BASE = 18550
base.base.base.DISPLAY_BASE = 1770


if __name__ == "__main__":
    base.base.base.main()
