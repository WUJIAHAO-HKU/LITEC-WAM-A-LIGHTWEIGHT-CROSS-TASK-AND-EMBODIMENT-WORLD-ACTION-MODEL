#!/usr/bin/env python3
"""Screen six-route observation-progress recovery on OpenFridge seed 73."""

from __future__ import annotations

import run_phase920a_rlbench_open_fridge_isolated8 as base


runner = base.runner
runner.SEEDS = (730073,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "6",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase932-open-fridge-progress-top6-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase932_open_fridge_progress_top6_screen": {
        "task": "open_fridge",
        "seed": 730073,
        "baseline_success": False,
        "observation_conditioned_candidate_count": 6,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
