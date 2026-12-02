#!/usr/bin/env python3
"""Smoke-test route-47 exact retry on train-heldout seed 730080."""

from __future__ import annotations

import run_phase422_plug_route47_retry_full10 as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase423_rlbench_plug_route47_retry_seed80"
trial.trial.base.SEEDS = (730080,)
trial.trial.base.PARALLEL = 1
trial.trial.base.PORT_BASE = 19690
trial.trial.base.DISPLAY_BASE = 2830


if __name__ == "__main__":
    trial.trial.base.main()
