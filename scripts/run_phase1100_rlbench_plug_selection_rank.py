#!/usr/bin/env python3
"""Collect strict selection-only PlugCharger outcomes for route ranks 0--3."""

from __future__ import annotations

import os

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


RANK = int(os.environ["PHASE1100_RANK"])
if RANK not in {0, 1, 2, 3}:
    raise ValueError("PHASE1100_RANK must be one of 0, 1, 2, 3")

TASK = "plug_charger_in_power_supply"
runner = base.runner
runner.TASKS = (TASK,)
# Protocol-reserved model-selection episodes only.  The 72--79 gate and
# 80--89 official validation sets remain untouched.
runner.SEEDS = tuple(range(730064, 730072))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-route-rank",
        str(RANK),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1100-plug-selection-route-rank.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1100_plug_selection_route_rank": {
        "task": TASK,
        "retrieval_rank_zero_based": RANK,
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "official_validation_episode_indices": [80, 89],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
