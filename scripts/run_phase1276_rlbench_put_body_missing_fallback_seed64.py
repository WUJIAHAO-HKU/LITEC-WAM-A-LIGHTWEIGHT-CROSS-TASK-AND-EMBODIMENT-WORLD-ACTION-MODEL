#!/usr/bin/env python3
"""Screen observation-confidence fallback on the regressed Put seed 730064."""

from __future__ import annotations

import run_phase1274_rlbench_put_champion_selection_baseline as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-body-missing-baseline-fallback",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1276-put-body-missing-fallback-seed64.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1276_put_body_missing_confidence_fallback": {
        "task": "put_umbrella_in_umbrella_stand",
        "seed": 730064,
        "trigger": "ordinary RGB-D umbrella body geometry unavailable",
        "fallback": "uncorrected frozen-body nearest-neighbour route",
        "historical_parent_success_steps": 41,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
