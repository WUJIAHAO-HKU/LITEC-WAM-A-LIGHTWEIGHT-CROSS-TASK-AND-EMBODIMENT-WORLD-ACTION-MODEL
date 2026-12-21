#!/usr/bin/env python3
"""Observation-driven Plug recovery on strict selection episodes 64--71."""

from __future__ import annotations

import run_phase820_rlbench_plug_selection_trainonly_margin2mm as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-search",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase833-plug-selection-contact-search.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase833_observation_driven_contact_search": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "terminal_extension_m": 0.002,
        "trigger": (
            "policy-visible endpoint pose residual or continued episode after "
            "release; no task state"
        ),
        "candidate_offsets_m": [0.0025, 0.005],
        "candidate_yaws_rad": [-0.035, 0.035],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
