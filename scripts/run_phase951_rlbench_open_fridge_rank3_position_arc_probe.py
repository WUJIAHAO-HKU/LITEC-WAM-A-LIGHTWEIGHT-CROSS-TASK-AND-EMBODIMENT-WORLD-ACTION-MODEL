#!/usr/bin/env python3
"""Focused seed67 probe for rank-3 route plus position-only arc continuation."""

from __future__ import annotations

import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
RANK = 3

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730067,)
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
        "--trajectory-route-open-fridge-arc-extension",
        "0.03",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase951-open-fridge-rank3-position-arc-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
        "phase951_open_fridge_rank3_position_arc_probe": {
        "task": TASK,
            "forced_route_rank": RANK,
            "position_only_arc_extension_m": 0.03,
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
