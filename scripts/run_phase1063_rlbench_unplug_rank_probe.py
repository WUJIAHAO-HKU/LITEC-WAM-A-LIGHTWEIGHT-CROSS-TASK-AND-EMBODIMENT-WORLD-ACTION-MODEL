#!/usr/bin/env python3
"""Start-from-reset alternate retrieval-rank probe for UnplugCharger seed730078."""

from __future__ import annotations

import os

import run_phase1062_rlbench_champion_plus_openmic_gate as base


RANK = int(os.environ["PHASE1063_RANK"])
if RANK not in {1, 2, 3}:
    raise ValueError("unsupported Phase1063 rank")

runner = base.runner
runner.TASKS = ("unplug_charger",)
runner.SEEDS = (730078,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1063-unplug-rank-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1063_unplug_rank_probe": {
        "development_seed": 730078,
        "retrieval_rank_zero_based": RANK,
        "original_top1_train_route_index": 16,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
