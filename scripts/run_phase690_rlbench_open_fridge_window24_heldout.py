#!/usr/bin/env python3
"""Held-out gate for OpenFridge window-24 recovery."""

from __future__ import annotations

import run_phase689_rlbench_open_fridge_window24_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase690-open-fridge-window24-heldout.v1"
runner.POLICY_METADATA_EXTRA["open_fridge_window24_calibration"]["calibration_only"] = False
runner.POLICY_METADATA_EXTRA["open_fridge_window24_calibration"]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
