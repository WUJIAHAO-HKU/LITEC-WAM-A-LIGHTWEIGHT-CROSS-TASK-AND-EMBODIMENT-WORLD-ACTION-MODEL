#!/usr/bin/env python3
"""Unchanged-policy replay of Plug seed730072 to measure contact stability."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = (730072,)
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase817-plug-seed72-replay.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase817_unchanged_policy_replay": {
        "task": "plug_charger_in_power_supply",
        "seed": 730072,
        "purpose": "measure same-policy contact-dynamics repeatability",
        "used_for_parameter_selection": False,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
