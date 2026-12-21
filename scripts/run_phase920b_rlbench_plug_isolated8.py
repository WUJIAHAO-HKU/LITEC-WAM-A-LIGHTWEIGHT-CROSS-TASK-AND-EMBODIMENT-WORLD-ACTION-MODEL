#!/usr/bin/env python3
"""Isolated fixed-seed reproducibility audit for unchanged PlugCharger."""

from __future__ import annotations

import run_phase919_rlbench_strict_composite_v29_endpoint_rank0 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase920b-plug-isolated8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase920b_unchanged_task_reproducibility_audit": {
        "task": "plug_charger_in_power_supply",
        "phase913_successes": 2,
        "phase919_parallel8_successes": 1,
        "policy_changed_for_task": False,
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
