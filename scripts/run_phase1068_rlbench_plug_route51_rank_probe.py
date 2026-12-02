#!/usr/bin/env python3
"""Sequential rank8--15 probes for the stable PlugCharger route51 failure."""

from __future__ import annotations

import os

import run_phase1065_rlbench_strict_composite_v33 as base


RANK = int(os.environ["PHASE1068_RANK"])
if RANK not in set(range(8, 16)):
    raise ValueError("unsupported Phase1068 rank")

runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1068-plug-route51-rank-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1068_plug_route51_rank_probe": {
        "development_seed": 730073,
        "retrieval_rank_zero_based": RANK,
        "original_top1_train_route_index": 51,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
