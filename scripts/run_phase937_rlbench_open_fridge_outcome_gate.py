#!/usr/bin/env python3
"""Evaluate the CV-selected route-outcome scorer on untouched gate seeds."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


runner = base.runner
CHECKPOINT = (
    runner.ROOT
    / "results/phase936_rlbench_open_fridge_route_outcome_scorer/route_outcome_best.pt"
)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-outcome-checkpoint",
        str(CHECKPOINT),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase937-open-fridge-route-outcome-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase937_selection_outcome_sparse_router": {
        "checkpoint": str(CHECKPOINT),
        "optimization_route_episode_indices": [0, 63],
        "closed_loop_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
