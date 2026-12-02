#!/usr/bin/env python3
"""Isolated observation-triggered post-release reroute on Put selection states."""

from __future__ import annotations

import run_phase1274_rlbench_put_champion_selection_baseline as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-post-release-retry",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1275-put-postrelease-retry-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1275_observation_triggered_postrelease_retry": {
        "task": "put_umbrella_in_umbrella_stand",
        "trigger": (
            "continued ordinary RGB-D observation after an authorized release "
            "with a still-visible umbrella body"
        ),
        "maximum_reroutes": 1,
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
