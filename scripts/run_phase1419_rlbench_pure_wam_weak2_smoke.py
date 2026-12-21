#!/usr/bin/env python3
"""Read-only closed-loop smoke of the learned EI-WAM action path, no routes."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


runner.TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
)
runner.SEEDS = (730072, 730073)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1419-pure-wam-weak2-smoke.v1"
runner.POLICY_METADATA_EXTRA = {
    "diagnostic_only": True,
    "not_an_mt15_or_five_task_score": True,
    "train_seed_range": [730000, 730063],
    "development_gate_seed_range": [730072, 730073],
    "no_train_or_selection_use_of_gate_outcomes": True,
}


if __name__ == "__main__":
    runner.main()
