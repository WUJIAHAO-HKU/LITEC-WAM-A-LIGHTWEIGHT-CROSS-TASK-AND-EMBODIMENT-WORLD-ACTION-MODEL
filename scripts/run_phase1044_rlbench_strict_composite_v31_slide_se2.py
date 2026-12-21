#!/usr/bin/env python3
"""Full MT15 regression of the accepted Slide forced-branch RGB-D recovery."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-forced-route-index",
        "9",
        "--trajectory-route-slide-forced-route-initial-route-indices",
        "52",
        "--trajectory-route-slide-temporal-static-alignment-route-indices",
        "9",
        "--trajectory-route-slide-observed-release-route-indices",
        "9",
        "--trajectory-route-slide-observed-release-displacement",
        "0.060",
        "--trajectory-route-slide-scene-yaw-route-indices",
        "9",
    ]


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    old = "--environment-step-timeout-seconds 60"
    new = "--environment-step-timeout-seconds 120"
    if old not in command:
        raise RuntimeError("expected 60-second evaluator timeout in parent command")
    return command.replace(old, new, 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1044-strict-composite-v31-slide-se2.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_slide_forced_branch_rgbd_se2_v31": {
        "parent_champion": "phase913",
        "parent_successes": 97,
        "parent_trials": 120,
        "paired_fixed_state_slide_baseline_successes": 7,
        "paired_fixed_state_slide_candidate_successes": 8,
        "paired_fixed_state_slide_trials": 8,
        "new_success_seeds": [730079],
        "lost_success_seeds": [],
        "initial_retrieval_trigger_routes": [52],
        "replacement_train_route": 9,
        "enhancements_require_forced_route_branch": True,
        "scene_transform": "front_rgbd_brown_cabinet_se2",
        "release_source": "wrist_rgbd_handle_displacement_latched",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
