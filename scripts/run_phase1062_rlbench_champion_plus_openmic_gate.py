#!/usr/bin/env python3
"""Full MT15 regression: accepted Phase913 champion plus OpenMicrowave gate."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-microwave-rank2-initial-route-indices",
        "23",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1062-champion-plus-openmic-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1062_champion_plus_openmic_gate": {
        "parent_champion": "results/phase913_rlbench_strict_composite_v28_put_sparse_body/summary.json",
        "parent_successes": 97,
        "parent_trials": 120,
        "open_microwave_initial_train_route_index": 23,
        "open_microwave_selected_retrieval_rank_zero_based": 2,
        "open_microwave_replication_successes": 1,
        "open_microwave_replication_trials": 1,
        "open_microwave_gate8_successes": 8,
        "open_microwave_gate8_trials": 8,
        "acceptance": "strictly_more_than_97_of_120_with_no_protocol_violation",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
