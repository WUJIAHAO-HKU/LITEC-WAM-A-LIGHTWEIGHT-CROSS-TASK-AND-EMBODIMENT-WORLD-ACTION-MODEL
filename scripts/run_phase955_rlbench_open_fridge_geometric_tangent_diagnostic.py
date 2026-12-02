#!/usr/bin/env python3
"""Focused seed66 diagnostic for color-free local RGB-D tangent recovery."""

from __future__ import annotations

import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730066,)
STATE_BANK = runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-visual-tangent-recovery",
        "--trajectory-route-open-fridge-visual-tangent-step", "0.008",
        "--trajectory-route-open-fridge-visual-tangent-steps", "24",
        "--trajectory-route-open-fridge-visual-tangent-min-progress", "0.50",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase955-open-fridge-geometric-tangent-diagnostic.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase955_open_fridge_geometric_tangent_diagnostic": {
        "state_bank": str(STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "activation": "one post-grasp visual progress stall",
        "rgbd_view": "front",
        "photometric_filter": False,
        "live_rgbd_tangent_step_m": 0.008,
        "maximum_recovery_steps": 24,
        "minimum_latched_progress": 0.50,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
