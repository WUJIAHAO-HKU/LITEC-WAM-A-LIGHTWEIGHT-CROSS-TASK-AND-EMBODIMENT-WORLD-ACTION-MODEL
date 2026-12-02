#!/usr/bin/env python3
"""Start-from-reset alternate-rank probe for OpenMicrowave seed730073."""

from __future__ import annotations

import os

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


RANK = int(os.environ["PHASE1058_RANK"])
if RANK not in {1, 2, 3}:
    raise ValueError("unsupported Phase1058 rank")

runner = base.runner
runner.TASKS = ("open_microwave",)
runner.SEEDS = (730073,)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1058-open-microwave-rank-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1058_open_microwave_rank_probe": {
        "development_seed": 730073,
        "retrieval_rank_zero_based": RANK,
        "original_top1_train_route_index": 23,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
