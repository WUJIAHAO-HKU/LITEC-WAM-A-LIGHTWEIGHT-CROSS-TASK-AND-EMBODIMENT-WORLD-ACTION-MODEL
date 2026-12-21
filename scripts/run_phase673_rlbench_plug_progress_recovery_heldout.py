#!/usr/bin/env python3
"""Held-out gate for Plug learned-progress alternate-route recovery."""

from __future__ import annotations

import run_phase672_rlbench_plug_progress_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase673-plug-progress-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA["plug_progress_route_recovery"]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
