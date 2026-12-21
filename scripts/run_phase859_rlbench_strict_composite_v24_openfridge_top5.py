#!/usr/bin/env python3
"""Full MT15 regression with accepted task-isolated OpenFridge top-5 recovery."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-after",
        "12",
        "--trajectory-route-alternate-tasks",
        "close_microwave",
        "open_fridge",
        "--trajectory-route-alternate-max-candidates",
        "5",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase859-strict-composite-v24-openfridge-top5.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_fridge_top5_recovery": {
        "selection_decision": (
            "results/phase856_rlbench_open_fridge_top5_pair/decision.json"
        ),
        "development_decision": (
            "results/phase858_rlbench_open_fridge_top5_dev_decision/decision.json"
        ),
        "task_local_maximum_train_only_route_candidates": 5,
        "activation": "observation-progress cursor stall below incomplete threshold",
        "task_allowlist": ["open_fridge"],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
