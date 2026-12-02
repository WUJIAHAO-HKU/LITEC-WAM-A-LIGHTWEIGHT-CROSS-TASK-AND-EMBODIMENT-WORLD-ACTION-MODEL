#!/usr/bin/env python3
"""One-seed trigger smoke for Phase516 cursor-progress recovery."""

from __future__ import annotations

import run_phase516_rlbench_trainonly_cursor_progress_multiroute_gate as phase516


phase516.runner.TASKS = ("plug_charger_in_power_supply",)
phase516.runner.SEEDS = (730073,)
phase516.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase516-cursor-progress-smoke.v1"
)


if __name__ == "__main__":
    phase516.runner.main()
