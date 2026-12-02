#!/usr/bin/env python3
"""Screen a train-plausible endpoint correction bound on failed Put seeds."""

from __future__ import annotations

import run_phase918_rlbench_put_endpoint_rank0_paired8 as base


runner = base.runner
runner.SEEDS = (730073, 730078)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-endpoint-max-correction",
        "0.08",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1091-put-endpoint-bound-pair.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1091_endpoint_correction_bound": {
        "task": "put_umbrella_in_umbrella_stand",
        "screen_seeds": [730073, 730078],
        "parent_successes": 0,
        "maximum_endpoint_correction_m": 0.08,
        "preserved_accepted_seed77_correction_m": 0.01887,
        "rejected_seed73_correction_m": 0.17611,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
