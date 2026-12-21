#!/usr/bin/env python3
"""One held-out seed smoke for Phase521 recovery activation."""

from __future__ import annotations

import run_phase521_rlbench_heldout_visual_outcome_gate as phase521


phase521.runner.TASKS = ("plug_charger_in_power_supply",)
phase521.runner.SEEDS = (730076,)
phase521.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase521-heldout-visual-outcome-smoke.v1"
)


if __name__ == "__main__":
    phase521.runner.main()
