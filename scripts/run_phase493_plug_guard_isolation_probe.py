#!/usr/bin/env python3
"""Verify PlugCharger after isolating the near-zero path guard to OpenFridge."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase487_plug_route47_seating_full10 as phase487  # noqa: E402


phase487.trial.base.OUT = ROOT / "results/phase493_rlbench_plug_guard_isolation_probe"
phase487.trial.base.SEEDS = (730080,)
phase487.trial.base.PARALLEL = 1
phase487.trial.base.PORT_BASE = 22000
phase487.trial.base.DISPLAY_BASE = 4200


if __name__ == "__main__":
    phase487.trial.base.main()
