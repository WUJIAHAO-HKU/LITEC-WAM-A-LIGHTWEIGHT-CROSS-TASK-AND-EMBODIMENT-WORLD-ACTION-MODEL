#!/usr/bin/env python3
"""Fixed-state Slide gate for the route-52-to-9 RGB-D SE(2) recovery."""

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
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1038-slide-gated-se2-fixed8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1038_slide_route52_to9_gated_se2": {
        "task": TASK,
        "initial_retrieval_trigger_routes": [52],
        "replacement_train_route": 9,
        "scene_transform": "front_rgbd_brown_cabinet_se2",
        "release_source": "wrist_rgbd_handle_displacement_latched",
        "release_threshold_m": 0.060,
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
