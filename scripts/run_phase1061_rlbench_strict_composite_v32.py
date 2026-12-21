#!/usr/bin/env python3
"""Full MT15 regression for the two independently gated sparse improvements."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-confirmations",
        "2",
        "--trajectory-route-open-microwave-rank2-initial-route-indices",
        "23",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1061-strict-composite-v32.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1061_strict_composite_v32": {
        "parent_full_regression": "results/phase1046_rlbench_strict_mixed_fixed_v31/summary.json",
        "accepted_champion": "results/phase913_rlbench_strict_composite_v28_put_sparse_body/summary.json",
        "accepted_champion_successes": 97,
        "accepted_champion_trials": 120,
        "slide_confirmed_release": {
            "consecutive_rgbd_displacement_confirmations": 2,
            "gate8_successes": 8,
            "gate8_trials": 8,
            "hard_seed_total_repetitions": 4,
            "hard_seed_total_successes": 4,
        },
        "open_microwave_sparse_rank2_gate": {
            "initial_train_route_index": 23,
            "selected_retrieval_rank_zero_based": 2,
            "replication_successes": 1,
            "replication_trials": 1,
            "gate8_successes": 8,
            "gate8_trials": 8,
        },
        "acceptance": "strictly_more_than_97_of_120_with_no_protocol_violation",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
