#!/usr/bin/env python3
"""Paired fixed-state selection for progress-preserving OpenFridge route splice."""

from __future__ import annotations

import os
import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
VARIANT = os.environ.get("EIWAM_PHASE939_VARIANT", "baseline")
if VARIANT not in {"baseline", "progress_splice"}:
    raise ValueError("EIWAM_PHASE939_VARIANT must be baseline or progress_splice")

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730064, 730072))
STATE_BANK = runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if VARIANT == "progress_splice":
        command += [
            "--trajectory-route-open-fridge-progress-route-splice",
            "--trajectory-route-open-fridge-progress-route-splice-max-shift",
            "0.40",
        ]
    return command


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase939-open-fridge-{VARIANT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase939_progress_preserving_route_splice": {
        "variant": VARIANT,
        "state_bank": str(STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "route_splice_uses_policy_visible_observation_progress": True,
        "route_suffixes_are_train_only": True,
        "maximum_rigid_splice_alignment_m": 0.40,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
