#!/usr/bin/env python3
"""Held-out gate for PutUmbrella forced cursor-stall recovery."""

from __future__ import annotations

import run_phase679_rlbench_put_forced_cursor_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase680-put-forced-cursor-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA["put_forced_cursor_recovery"]["calibration_only"] = False
runner.POLICY_METADATA_EXTRA["put_forced_cursor_recovery"]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
