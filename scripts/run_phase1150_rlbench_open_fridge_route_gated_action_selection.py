#!/usr/bin/env python3
"""Selection test for route-gated OpenFridge world-action correction."""

from __future__ import annotations

import run_phase1132_rlbench_open_fridge_champion_action_selection as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-dualview-action-route-indices",
        "25",
        "30",
        "45",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1150-open-fridge-route-gated-action-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1150_route_gated_world_action": {
        "activation_route_indices": [25, 30, 45],
        "activation_source": "selection-only new-success nearest train routes",
        "selection_baseline_successes": 2,
        "global_action_candidate_successes": 5,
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
