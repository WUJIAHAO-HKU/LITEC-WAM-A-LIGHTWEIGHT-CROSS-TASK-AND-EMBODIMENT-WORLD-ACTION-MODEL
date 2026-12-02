#!/usr/bin/env python3
"""Unmodified Plug policy on protocol selection episodes 64--71."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase819-plug-selection-baseline.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase819_selection_baseline": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
