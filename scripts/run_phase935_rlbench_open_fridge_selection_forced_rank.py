#!/usr/bin/env python3
"""Collect protocol-selection outcomes for one forced OpenFridge route rank."""

from __future__ import annotations

import os
import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
RANK = int(os.environ.get("EIWAM_FORCED_ROUTE_RANK", "0"))
if not 0 <= RANK <= 7:
    raise ValueError("EIWAM_FORCED_ROUTE_RANK must be in [0, 7]")

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730064, 730072))
STATE_BANK = (
    runner.ROOT
    / "results/phase882_rlbench_open_fridge_selection_state_bank"
)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank",
        str(RANK),
        # Attribute the terminal outcome to the selected initial route.  The
        # learned router is evaluated later with recovery re-enabled.
        "--trajectory-route-max-candidates",
        "1",
        "--trajectory-route-alternate-max-candidates",
        "1",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase935-open-fridge-selection-rank{RANK}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase935_open_fridge_route_outcome_collection": {
        "task": TASK,
        "forced_route_rank": RANK,
        "state_bank": str(STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "maximum_route_candidates": 1,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
