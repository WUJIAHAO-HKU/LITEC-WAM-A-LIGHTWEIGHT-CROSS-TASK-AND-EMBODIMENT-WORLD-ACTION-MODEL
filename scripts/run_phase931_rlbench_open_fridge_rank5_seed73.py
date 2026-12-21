#!/usr/bin/env python3
"""Screen bounded rank-2 then rank-5 OpenFridge fallback on a current failure."""

from __future__ import annotations

import run_phase920a_rlbench_open_fridge_isolated8 as base


runner = base.runner
runner.SEEDS = (730073,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-rank2-fallback",
        "--trajectory-route-open-fridge-rank5-fallback",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase931-open-fridge-rank5-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase931_open_fridge_bounded_rank5_screen": {
        "task": "open_fridge",
        "seed": 730073,
        "baseline_success": False,
        "fallback_ranks": [2, 5],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
