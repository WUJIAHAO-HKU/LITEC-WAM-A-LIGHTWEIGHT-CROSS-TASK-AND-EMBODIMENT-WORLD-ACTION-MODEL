#!/usr/bin/env python3
"""Single-process fixed-state OpenFridge gate with the accepted Pick branch loaded."""

from __future__ import annotations

import run_phase981_rlbench_open_fridge_arc10mm_gate as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-pick-object-only-route",
        "--trajectory-route-pick-grasp-height-offset",
        "0.015",
        "--trajectory-route-pick-final-alignment-max-shift",
        "0.40",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1084-open-fridge-fixed-pick-composite-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1084_fixed_open_fridge_with_pick_branch": {
        "open_fridge_parent_gate": (
            "results/phase981_rlbench_open_fridge_arc10mm_gate/summary.json"
        ),
        "open_fridge_parent_successes": 5,
        "open_fridge_trials": 8,
        "pick_parent_gate": (
            "results/phase1082_rlbench_pick_factorized_endpoint_gate8/summary.json"
        ),
        "pick_parent_successes": 8,
        "pick_trials": 8,
        "execution_parallelism": 1,
        "state_initialization": "fixed-state bank with fingerprint verification",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
