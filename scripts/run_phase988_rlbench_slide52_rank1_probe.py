#!/usr/bin/env python3
"""Single fixed-state probe for route-52 reliability fallback to rank 1."""

from __future__ import annotations

import shlex

import run_phase978_rlbench_strict_composite_v30_endpoint_timeout120 as base


TASK = "slide_cabinet_open"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase883_rlbench_slide_state_bank"


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-rank1-initial-route-indices",
        "52",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase988-slide52-rank1-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase988_slide52_rank1_reliability_gate": {
        "task": TASK,
        "seed": 730079,
        "unreliable_top1_train_route_indices": [52],
        "fallback_rank": 1,
        "state_bank": str(STATE_BANK),
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
