#!/usr/bin/env python3
"""Paired fixed-reset SlideCabinet gate for two task-local recovery ideas."""

from __future__ import annotations

import os
import shlex

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


TASK = "slide_cabinet_open"
VARIANT = os.environ.get("PHASE883_VARIANT", "baseline").strip().lower()
if VARIANT not in {
    "baseline", "forward52", "alternate5", "rescue", "postrelease_rescue",
    "state_reset_rescue", "wide_extend20", "wide_extend40", "sparse_wide20",
}:
    raise ValueError(
        "PHASE883_VARIANT must be baseline, forward52, alternate5, rescue, "
        "postrelease_rescue, state_reset_rescue, wide_extend20, wide_extend40, "
        "or sparse_wide20"
    )

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase883_rlbench_slide_state_bank"


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if VARIANT == "forward52":
        command += [
            "--trajectory-route-observation-progress-forward-only-tasks", TASK,
            "--trajectory-route-observation-progress-forward-only-route-indices",
            "20", "52",
        ]
    elif VARIANT == "alternate5":
        command += [
            "--trajectory-route-alternate-after", "12",
            "--trajectory-route-alternate-tasks", TASK,
            "--trajectory-route-alternate-max-candidates", "5",
        ]
    elif VARIANT == "rescue":
        command += [
            "--trajectory-route-observation-progress-forward-only-tasks", TASK,
            "--trajectory-route-observation-progress-forward-only-route-indices",
            "3", "9", "20", "52",
            "--trajectory-route-alternate-after", "12",
            "--trajectory-route-alternate-tasks", TASK,
            "--trajectory-route-alternate-max-candidates", "5",
        ]
    elif VARIANT == "postrelease_rescue":
        command += [
            "--trajectory-route-observation-progress-postrelease-forward-only-tasks",
            TASK,
            "--trajectory-route-alternate-after", "12",
            "--trajectory-route-alternate-tasks", TASK,
            "--trajectory-route-alternate-max-candidates", "5",
        ]
    elif VARIANT == "state_reset_rescue":
        command += [
            "--trajectory-route-observation-progress-postrelease-forward-only-tasks",
            TASK,
            "--trajectory-route-observation-progress-reset-on-alternate-tasks",
            TASK,
            "--trajectory-route-alternate-after", "12",
            "--trajectory-route-alternate-tasks", TASK,
            "--trajectory-route-alternate-max-candidates", "5",
        ]
    elif VARIANT == "wide_extend20":
        command += [
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
            "--trajectory-route-slide-preclose-reach-gate", "0.015",
            "--trajectory-route-slide-pull-extension", "0.020",
        ]
    elif VARIANT == "wide_extend40":
        command += [
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
            "--trajectory-route-slide-preclose-reach-gate", "0.015",
            "--trajectory-route-slide-pull-extension", "0.040",
        ]
    elif VARIANT == "sparse_wide20":
        command += [
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
            "--trajectory-route-slide-preclose-reach-gate", "0.015",
            "--trajectory-route-slide-pull-extension", "0.020",
            "--trajectory-route-slide-wide-recovery-route-indices", "3", "9",
        ]
    return command


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase883-slide-{VARIANT}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase883_fixed_slide_gate": {
        "variant": VARIANT,
        "state_bank": str(STATE_BANK),
        "task": TASK,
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
