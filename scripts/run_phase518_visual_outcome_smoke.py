#!/usr/bin/env python3
"""One-seed trigger smoke for Phase518 visual-outcome recovery."""

from __future__ import annotations

import run_phase518_rlbench_trainonly_visual_outcome_multiroute_gate as phase518


phase518.runner.TASKS = ("put_umbrella_in_umbrella_stand",)
phase518.runner.SEEDS = (730072,)
phase518.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase518-visual-outcome-smoke.v1"
)


if __name__ == "__main__":
    phase518.runner.main()
