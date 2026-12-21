#!/usr/bin/env python3
"""Robust Plug endpoint plus observation-driven recovery on selection 64--71."""

from __future__ import annotations

import run_phase835_rlbench_plug_selection_robust_endpoint as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-search",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase837-plug-selection-robust-contact.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase837_robust_endpoint_contact_search": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "robust_endpoint": True,
        "observation_driven_contact_search": True,
        "terminal_extension_m": 0.0,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
