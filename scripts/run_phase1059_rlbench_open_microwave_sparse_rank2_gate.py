#!/usr/bin/env python3
"""Replicate the OpenMicrowave sparse rank-2 gate on the stable failure seed."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


runner = base.runner
runner.TASKS = ("open_microwave",)
runner.SEEDS = (730073,)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-microwave-rank2-initial-route-indices",
        "23",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1059-open-microwave-sparse-rank2-replication.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1059_open_microwave_sparse_rank2_gate": {
        "development_seed": 730073,
        "initial_train_route_index": 23,
        "selected_retrieval_rank_zero_based": 2,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
