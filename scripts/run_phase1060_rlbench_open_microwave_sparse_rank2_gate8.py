#!/usr/bin/env python3
"""Eight-seed no-regression gate for the OpenMicrowave sparse rank-2 route."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


runner = base.runner
runner.TASKS = ("open_microwave",)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-microwave-rank2-initial-route-indices",
        "23",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1060-open-microwave-sparse-rank2-gate8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1060_open_microwave_sparse_rank2_gate": {
        "development_seeds": list(runner.SEEDS),
        "initial_train_route_index": 23,
        "selected_retrieval_rank_zero_based": 2,
        "baseline_successes": 7,
        "baseline_trials": 8,
        "acceptance": "at_least_8_of_8_and_no_lost_baseline_success_seed",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
