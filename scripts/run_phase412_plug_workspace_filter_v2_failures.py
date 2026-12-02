#!/usr/bin/env python3
"""Retest PlugCharger failures with workspace-filtered carry verification."""

from __future__ import annotations

import run_phase354_plug_sparse_rank1_gate_full10 as trial


trial.base.OUT = (
    trial.base.ROOT
    / "results/phase412_rlbench_plug_workspace_filter_v2_failures"
)
trial.base.SEEDS = (
    730080,
    730082,
    730084,
    730085,
    730087,
    730088,
    730089,
)
trial.base.PARALLEL = 3
trial.base.PORT_BASE = 19570
trial.base.DISPLAY_BASE = 2700


if __name__ == "__main__":
    trial.base.main()
