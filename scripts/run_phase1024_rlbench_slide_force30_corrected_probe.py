#!/usr/bin/env python3
"""Corrected fixed-state diagnostic of train-only Slide episode30."""

from __future__ import annotations

import run_phase1023_rlbench_slide_force30_probe as base

runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1024-slide-force30-corrected.v1"

if __name__ == "__main__":
    runner.main()
