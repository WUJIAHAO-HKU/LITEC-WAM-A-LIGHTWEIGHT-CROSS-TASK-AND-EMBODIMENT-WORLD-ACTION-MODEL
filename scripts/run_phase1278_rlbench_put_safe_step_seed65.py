#!/usr/bin/env python3
"""Screen a safer Cartesian step on the persistent Put planner-timeout state."""

from __future__ import annotations

import run_phase1277_rlbench_put_body_missing_fallback_selection as base


runner = base.runner
runner.SEEDS = (730065,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-step", "0.02",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1278-put-safe-step-seed65.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1278_put_safe_cartesian_step": {
        "task": "put_umbrella_in_umbrella_stand",
        "seed": 730065,
        "maximum_step_m": 0.02,
        "baseline_failure": "EnvironmentStepTimeoutError at policy step 42",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
