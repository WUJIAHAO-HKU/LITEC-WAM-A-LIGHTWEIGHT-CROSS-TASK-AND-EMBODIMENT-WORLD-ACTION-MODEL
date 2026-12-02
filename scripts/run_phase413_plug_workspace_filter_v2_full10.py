#!/usr/bin/env python3
"""Full ten-seed regression for workspace-filtered PlugCharger recovery."""

from __future__ import annotations

import run_phase354_plug_sparse_rank1_gate_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase413_rlbench_plug_workspace_filter_v2_full10"
trial.base.SEEDS = tuple(range(730080, 730090))
trial.base.PARALLEL = 3
trial.base.PORT_BASE = 19580
trial.base.DISPLAY_BASE = 2710


if __name__ == "__main__":
    trial.base.main()
