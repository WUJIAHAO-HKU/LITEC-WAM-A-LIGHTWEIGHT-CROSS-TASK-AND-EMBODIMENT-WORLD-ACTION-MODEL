#!/usr/bin/env python3
"""Check that the socket-only Plug endpoint preserves the known seed-66 success."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
runner.SEEDS = (730066,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-endpoint-robust-residual",
        "--trajectory-route-plug-endpoint-socket-only",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1248-plug-seed66-socket-only-preservation.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1248_socket_only_preservation": {
        "episode_indices": [66, 66],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase1247_socket_only_endpoint",
        "purpose": "verify preservation of the sole historical selection success",
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
