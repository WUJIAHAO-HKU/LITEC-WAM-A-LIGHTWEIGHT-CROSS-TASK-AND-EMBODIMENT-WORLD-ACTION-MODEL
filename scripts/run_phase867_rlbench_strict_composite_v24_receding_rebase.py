#!/usr/bin/env python3
"""Full MT15 regression with selected OpenFridge receding route rebase."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-relative-stall-rebase",
        "--trajectory-route-open-fridge-relative-stall-rebase-max-shift",
        "0.12",
        "--trajectory-route-open-fridge-relative-stall-rebase-max-attempts",
        "3",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase867-strict-composite-v24-receding-rebase.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_fridge_receding_rebase": {
        "selection_decision": (
            "results/phase864_rlbench_open_fridge_receding_rebase_decision/decision.json"
        ),
        "development_decision": (
            "results/phase866_rlbench_open_fridge_receding_rebase_dev_decision/decision.json"
        ),
        "maximum_rebase_attempts": 3,
        "maximum_translation_per_rebase_m": 0.12,
        "task_allowlist": ["open_fridge"],
        "preserves_demonstrated_future_action_deltas": True,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
