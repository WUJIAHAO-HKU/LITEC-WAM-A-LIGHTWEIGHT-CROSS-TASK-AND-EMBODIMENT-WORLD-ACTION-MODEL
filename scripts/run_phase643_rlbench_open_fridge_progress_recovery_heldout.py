#!/usr/bin/env python3
"""Held-out development gate for Phase642 OpenFridge recovery."""

from __future__ import annotations

import run_phase642_rlbench_open_fridge_progress_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase643-open-fridge-progress-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_fridge_observation_progress_recovery": {
        **runner.POLICY_METADATA_EXTRA["open_fridge_observation_progress_recovery"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
