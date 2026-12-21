#!/usr/bin/env python3
"""One-seed smoke test for mesh-surface Put training-label export."""

from __future__ import annotations

import run_phase1412_rlbench_put_train_rollout_geometry as base


runner = base.runner
runner.SEEDS = (730000,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1412c-put-mesh-smoke.v1"


if __name__ == "__main__":
    runner.main()
