#!/usr/bin/env python3
"""Three-step receding train-route rebase on selection episodes 64--71."""

from __future__ import annotations

import run_phase861_rlbench_open_fridge_selection_relative_rebase as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-relative-stall-rebase-max-attempts",
        "3",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase863-open-fridge-selection-receding-rebase.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase863_open_fridge_receding_stall_rebase": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "maximum_rebase_attempts": 3,
        "maximum_translation_per_rebase_m": 0.12,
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
