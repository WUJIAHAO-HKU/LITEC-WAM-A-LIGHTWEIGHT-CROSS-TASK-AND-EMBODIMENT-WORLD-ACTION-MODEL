#!/usr/bin/env python3
"""OpenFridge relative train-route rebase on selection episodes 64--71."""

from __future__ import annotations

import run_phase855_rlbench_open_fridge_selection_baseline as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-relative-stall-rebase",
        "--trajectory-route-open-fridge-relative-stall-rebase-max-shift",
        "0.12",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase861-open-fridge-selection-relative-rebase.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase861_open_fridge_relative_stall_rebase": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "activation": "first observation-progress cursor stall",
        "maximum_translation_rebase_m": 0.12,
        "preserves_demonstrated_future_action_deltas": True,
        "hand_authored_pull_direction_used": False,
        "policy_privileged_state_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
