#!/usr/bin/env python3
"""Full MT15 confirmation of the selection-outcome OpenFridge router."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
CHECKPOINT = (
    runner.ROOT
    / "results/phase936_rlbench_open_fridge_route_outcome_scorer/route_outcome_best.pt"
)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-outcome-checkpoint",
        str(CHECKPOINT),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase938-strict-composite-v29-outcome-router.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_selection_outcome_sparse_router_v29": {
        "task_allowlist": ["open_fridge"],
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
