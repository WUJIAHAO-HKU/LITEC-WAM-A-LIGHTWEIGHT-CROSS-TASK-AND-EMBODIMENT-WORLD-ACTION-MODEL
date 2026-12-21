#!/usr/bin/env python3
"""Fixed-state selection gate for monotonic OpenFridge visual progress."""

from __future__ import annotations

import run_phase939_rlbench_open_fridge_progress_splice_selection as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "open_fridge",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase971-open-fridge-forward-only-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase971_open_fridge_forward_only_selection": {
        "state_bank": str(base.STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "visual_progress_is_monotonic": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
