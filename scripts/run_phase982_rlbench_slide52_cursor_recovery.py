#!/usr/bin/env python3
"""Fixed-state SlideCabinet gate for visual cursor-stall route recovery."""

from __future__ import annotations

import shlex

import run_phase978_rlbench_strict_composite_v30_endpoint_timeout120 as base


TASK = "slide_cabinet_open"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase883_rlbench_slide_state_bank"


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    # Preserve the accepted OpenFridge/CloseFridge allowlist while adding only
    # SlideCabinet. The trigger uses a stagnant route cursor plus the frozen,
    # train-only RGB-D progress head; the replacement is another train route.
    command += [
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        "open_fridge",
        "close_fridge",
        TASK,
        "--trajectory-route-observation-progress-reset-on-alternate-tasks",
        TASK,
    ]
    return command


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase982-slide-cursor-stall-recovery.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase982_slide_visual_cursor_stall_recovery": {
        "task": TASK,
        "trigger": "stagnant route cursor plus train-only RGB-D progress",
        "recovery": "next retrieved optimization-only trajectory",
        "state_bank": str(STATE_BANK),
        "maximum_train_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
