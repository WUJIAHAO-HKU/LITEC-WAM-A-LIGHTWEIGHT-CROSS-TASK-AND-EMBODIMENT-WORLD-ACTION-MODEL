#!/usr/bin/env python3
"""Train-only 2 mm terminal-contact margin on selection episodes 64--71."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-extension",
        "0.002",
    ]


runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase820-plug-selection-trainonly-margin2mm.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase820_trainonly_contact_margin": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "terminal_extension_m": 0.002,
        "derivation": "75th percentile of positive train-only leave-one-out axial residual, capped at 2 mm",
        "valid_training_episodes": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
