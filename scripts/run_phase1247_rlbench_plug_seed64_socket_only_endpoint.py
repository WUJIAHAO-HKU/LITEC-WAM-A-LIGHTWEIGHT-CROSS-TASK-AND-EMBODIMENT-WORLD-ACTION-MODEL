#!/usr/bin/env python3
"""Screen a lower-dimensional train-only Plug endpoint expert on seed 64."""

from __future__ import annotations

import run_phase819_rlbench_plug_selection_baseline as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-endpoint-robust-residual",
        "--trajectory-route-plug-endpoint-socket-only",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1247-plug-seed64-socket-only-endpoint.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1247_socket_only_endpoint": {
        "episode_indices": [64, 64],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase819_selection_baseline",
        "only_change": (
            "terminal XYZ expert excludes loose-charger nuisance geometry; "
            "grasp and orientation experts remain unchanged"
        ),
        "train_only_leave_one_episode_out_xyz_error_mm": {
            "baseline_full_geometry_mean": 5.922,
            "baseline_full_geometry_median": 4.872,
            "socket_only_mean": 5.535,
            "socket_only_median": 4.131,
        },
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
