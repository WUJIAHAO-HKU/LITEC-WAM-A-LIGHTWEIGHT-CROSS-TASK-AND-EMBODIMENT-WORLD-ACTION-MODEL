#!/usr/bin/env python3
"""Protocol-safe observable sparse body router on fixed PutUmbrella states."""

from __future__ import annotations

import shlex

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("put_umbrella_in_umbrella_stand",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase787_rlbench_put_state_bank"


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    task_option = "--trajectory-route-umbrella-grasp-alignment-tasks"
    if task_option in command:
        start = command.index(task_option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]
    return command + [
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        "take_umbrella_out_of_umbrella_stand",
        "put_umbrella_in_umbrella_stand",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815", "-0.028306", "-0.073352",
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-visual-insertion-depth", "0.012",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance", "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-body-rank1-translation-threshold", "0.06",
        "--trajectory-route-put-body-rank2-axis-threshold", "0.01",
        "--trajectory-route-put-body-rank2-translation-threshold", "0.06",
    ]


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    command = command.replace(" --max-steps 400 ", " --max-steps 160 ")
    return command + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase788-put-statebank-sparse-body.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase788_protocol_safe_sparse_body_router": {
        "state_bank": str(STATE_BANK),
        "source_algorithm": "phase485 observable sparse body gate",
        "legacy_route_episode_limit": 79,
        "enforced_route_episode_limit": 63,
        "development_episode_indices": [72, 79],
        "paired_task_max_steps": 160,
        "train_and_development_success_step_upper_bound": 75,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
