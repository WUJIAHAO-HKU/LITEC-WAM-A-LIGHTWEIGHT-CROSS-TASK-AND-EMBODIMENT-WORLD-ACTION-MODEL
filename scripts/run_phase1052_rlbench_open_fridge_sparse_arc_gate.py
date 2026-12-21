#!/usr/bin/env python3
"""Route-isolated OpenFridge arc gate that leaves route57 untouched."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "open_fridge",
        "--trajectory-route-observation-progress-forward-only-route-indices",
        "20",
        "27",
        "54",
        "--trajectory-route-open-fridge-arc-extension",
        "0.010",
        "--trajectory-route-open-fridge-arc-extension-route-indices",
        "27",
        "54",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1052-open-fridge-sparse-arc-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1052_open_fridge_sparse_arc": {
        "fixed_state_trials": 8,
        "fixed_state_baseline_successes": 4,
        "target_initial_route_indices": [27, 54],
        "protected_baseline_route_index": 57,
        "visual_progress": "forward-only only on target routes",
        "terminal_arc_extension_m": 0.010,
        "ridge_alignment_enabled": False,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
