#!/usr/bin/env python3
"""One-seed smoke test for Phase515 learned progress-stall route switching."""

from __future__ import annotations

import run_phase515_rlbench_trainonly_progress_stall_multiroute_gate as phase515


phase515.runner.TASKS = ("plug_charger_in_power_supply",)
phase515.runner.SEEDS = (730072,)
phase515.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase515-progress-stall-smoke.v1"
)


if __name__ == "__main__":
    phase515.runner.main()
