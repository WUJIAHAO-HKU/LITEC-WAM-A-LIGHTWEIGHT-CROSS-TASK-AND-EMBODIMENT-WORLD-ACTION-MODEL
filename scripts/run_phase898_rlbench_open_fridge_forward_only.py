#!/usr/bin/env python3
"""Task-isolated monotonic visual-phase candidate for OpenFridge."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        TASK,
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase898-open-fridge-forward-only.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase898_open_fridge_monotonic_visual_phase": {
        "task": TASK,
        "mechanism": "prevent learned visual phase from rewinding the executed route cursor",
        "activation_scope": "task-only",
        "state_bank": str(base.STATE_BANK),
        "maximum_train_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
