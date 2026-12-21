#!/usr/bin/env python3
"""Held-out gate for Plug observation-progress stall alternate recovery."""

from __future__ import annotations

import run_phase687_rlbench_plug_progress_stall_alternate_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase688-plug-progress-stall-alternate-heldout.v1"
runner.POLICY_METADATA_EXTRA["plug_visual_progress_stall_alternate_routes"]["calibration_only"] = False
runner.POLICY_METADATA_EXTRA["plug_visual_progress_stall_alternate_routes"]["heldout_development_used"] = True


if __name__ == "__main__":
    runner.main()
