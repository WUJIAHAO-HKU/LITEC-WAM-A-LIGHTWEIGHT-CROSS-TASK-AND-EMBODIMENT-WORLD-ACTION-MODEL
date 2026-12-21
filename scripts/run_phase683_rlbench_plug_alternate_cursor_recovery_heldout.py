#!/usr/bin/env python3
"""Held-out gate for Plug task-aware alternate-route cursor recovery."""

from __future__ import annotations

import run_phase682_rlbench_plug_alternate_cursor_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase683-plug-alternate-cursor-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA["plug_task_aware_alternate_routes"]["calibration_only"] = False
runner.POLICY_METADATA_EXTRA["plug_task_aware_alternate_routes"]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
