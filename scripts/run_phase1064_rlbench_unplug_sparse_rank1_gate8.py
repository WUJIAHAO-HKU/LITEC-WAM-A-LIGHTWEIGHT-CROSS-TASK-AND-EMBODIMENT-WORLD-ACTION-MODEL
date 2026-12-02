#!/usr/bin/env python3
"""Eight-seed no-regression gate for the UnplugCharger sparse rank-1 route."""

from __future__ import annotations

import run_phase1062_rlbench_champion_plus_openmic_gate as base


runner = base.runner
runner.TASKS = ("unplug_charger",)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-unplug-rank1-initial-route-indices",
        "16",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1064-unplug-sparse-rank1-gate8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1064_unplug_sparse_rank1_gate": {
        "initial_train_route_index": 16,
        "selected_retrieval_rank_zero_based": 1,
        "baseline_successes": 7,
        "baseline_trials": 8,
        "probe_alternate_rank_successes": 3,
        "probe_alternate_rank_trials": 3,
        "acceptance": "at_least_8_of_8_and_no_lost_baseline_success_seed",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
