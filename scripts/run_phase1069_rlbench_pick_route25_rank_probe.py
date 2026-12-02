#!/usr/bin/env python3
"""Alternate-rank probe for the stable PickAndLift route25 failure."""

from __future__ import annotations

import os

import run_phase1065_rlbench_strict_composite_v33 as base


RANK = int(os.environ["PHASE1069_RANK"])
if RANK not in {1, 2, 3}:
    raise ValueError("unsupported Phase1069 rank")

runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1069-pick-route25-rank-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1069_pick_route25_rank_probe": {
        "development_seed": 730079,
        "retrieval_rank_zero_based": RANK,
        "original_top1_train_route_index": 25,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
