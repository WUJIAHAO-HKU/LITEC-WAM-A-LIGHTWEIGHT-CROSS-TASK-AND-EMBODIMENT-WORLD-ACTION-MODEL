#!/usr/bin/env python3
"""Train-only robust Plug endpoint head on strict selection episodes 64--71."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-endpoint-robust-residual",
    ]


runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase835-plug-selection-robust-endpoint.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase835_trainonly_robust_endpoint": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "model": "socket-centred Huber iteratively reweighted ridge",
        "ridge_alpha": 1.0,
        "huber_iterations": 8,
        "huber_multiplier": 1.5,
        "adapter_parameters": 33,
        "optimization_only_oof_mean_position_error_m": 0.006077,
        "optimization_only_oof_p90_position_error_m": 0.008711,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
