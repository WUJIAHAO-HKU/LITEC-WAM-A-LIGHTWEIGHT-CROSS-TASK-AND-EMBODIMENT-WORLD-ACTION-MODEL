#!/usr/bin/env python3
"""Fixed-state Slide gate with temporally confirmed visual release."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = "slide_cabinet_open"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-confirmations",
        "2",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1048-slide-confirmed-release-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1048_slide_confirmed_release": {
        "fixed_state_trials": 8,
        "fixed_state_baseline_successes": 7,
        "required_consecutive_rgbd_observations": 2,
        "release_displacement_m": 0.060,
        "trigger_initial_route_indices": [52],
        "forced_train_route_index": 9,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
