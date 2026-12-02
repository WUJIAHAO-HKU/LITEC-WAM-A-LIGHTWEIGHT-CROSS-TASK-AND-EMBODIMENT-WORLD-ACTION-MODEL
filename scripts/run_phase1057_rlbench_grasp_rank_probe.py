#!/usr/bin/env python3
"""Alternate retrieval-rank probe for stable Pick/Take failures."""

from __future__ import annotations

import os

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = os.environ["PHASE1057_TASK"]
RANK = int(os.environ["PHASE1057_RANK"])
SEEDS = {
    "pick_and_lift": 730079,
    "take_umbrella_out_of_umbrella_stand": 730077,
}
if TASK not in SEEDS or RANK not in {1, 2, 3}:
    raise ValueError("unsupported Phase1057 probe")

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (SEEDS[TASK],)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1057-grasp-rank-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1057_grasp_rank_probe": {
        "task": TASK,
        "development_seed": SEEDS[TASK],
        "retrieval_rank_zero_based": RANK,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
