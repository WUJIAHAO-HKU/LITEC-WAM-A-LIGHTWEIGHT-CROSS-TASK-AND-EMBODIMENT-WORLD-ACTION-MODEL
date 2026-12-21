#!/usr/bin/env python3
"""Rebaseline OpenFridge under the current fixed-seed evaluator."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase781-open-fridge-rebaseline.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase781_rebaseline": {
        "purpose": "current-evaluator paired baseline before candidate promotion",
        "development_episode_indices": [72, 79],
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
