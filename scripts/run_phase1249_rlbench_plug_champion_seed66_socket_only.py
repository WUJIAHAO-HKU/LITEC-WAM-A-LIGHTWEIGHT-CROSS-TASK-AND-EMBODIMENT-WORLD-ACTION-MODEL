#!/usr/bin/env python3
"""Test socket-only endpoint prediction on the actual champion Plug parent."""

from __future__ import annotations

import os


# phase1100 is the strict-selection wrapper around the accepted phase913
# composite.  Rank zero produced the reproducible seed-730066 Plug success.
os.environ["PHASE1100_RANK"] = "0"
import run_phase1100_rlbench_plug_selection_rank as base  # noqa: E402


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
    "sparseroute-wam.rlbench-phase1249-plug-champion-seed66-socket-only.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1249_champion_parent_socket_only": {
        "episode_indices": [66, 66],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase913 composite via phase1100 rank0",
        "parent_seed66_success": True,
        "only_change": "train-only robust socket-only terminal XYZ expert",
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
