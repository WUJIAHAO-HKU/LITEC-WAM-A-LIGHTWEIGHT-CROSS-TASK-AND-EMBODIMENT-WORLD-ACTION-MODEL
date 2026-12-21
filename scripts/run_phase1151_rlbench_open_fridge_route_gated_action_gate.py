#!/usr/bin/env python3
"""Unseen fixed-state gate for route-gated OpenFridge world-action correction."""

from __future__ import annotations

import run_phase1133_rlbench_open_fridge_champion_action_gate as base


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
    "sparseroute-wam.rlbench-phase1151-open-fridge-route-gated-action-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1151_selected_route_gated_world_action": {
        "selection_artifact": (
            "results/phase1150_rlbench_open_fridge_route_gated_action_selection/summary.json"
        ),
        "activation_route_indices": [25, 30, 45],
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
