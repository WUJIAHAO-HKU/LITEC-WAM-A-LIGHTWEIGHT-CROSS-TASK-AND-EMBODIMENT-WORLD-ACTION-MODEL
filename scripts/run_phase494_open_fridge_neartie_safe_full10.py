#!/usr/bin/env python3
"""Re-evaluate the near-tie OpenFridge route with task-isolated path safety."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase488_open_fridge_neartie_rank5_full10 as phase488  # noqa: E402


phase488.trial.trial.trial.base.OUT = (
    ROOT / "results/phase494_rlbench_open_fridge_neartie_safe_full10"
)
phase488.trial.trial.trial.base.PARALLEL = 5
phase488.trial.trial.trial.base.PORT_BASE = 22100
phase488.trial.trial.trial.base.DISPLAY_BASE = 4250


if __name__ == "__main__":
    phase488.trial.trial.trial.base.main()
