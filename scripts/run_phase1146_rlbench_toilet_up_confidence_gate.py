#!/usr/bin/env python3
"""Untuned fixed-state gate for the selected ToiletSeatUp sparse router."""

from __future__ import annotations

import run_phase1145_rlbench_toilet_up_fixed_gate_baseline as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-rank1-initial-route-indices",
        "63",
        "--trajectory-route-toilet-rank1-max-retrieval-distance",
        "0.135",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1146-toilet-up-confidence-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1146_selected_toilet_rank1_confidence_gate": {
        "selection_artifact": (
            "results/phase1144_rlbench_toilet_up_confidence_gate_selection/summary.json"
        ),
        "nearest_train_episode_indices": [63],
        "maximum_retrieval_distance": 0.135,
        "fallback_retrieval_rank_zero_based": 1,
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_steps": 400,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
