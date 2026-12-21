#!/usr/bin/env python3
"""Revalidate the protocol-safe PutUmbrella sparse-body recovery on the latest body."""

from __future__ import annotations

import run_phase896_rlbench_strict_composite_v25_slide_robust as base


TASK = "put_umbrella_in_umbrella_stand"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730072,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        "take_umbrella_out_of_umbrella_stand",
        TASK,
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815",
        "-0.028306",
        "-0.073352",
        "--trajectory-route-put-preclose-reach-gate",
        "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-visual-insertion-depth",
        "0.012",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance",
        "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-body-rank1-translation-threshold",
        "0.06",
        "--trajectory-route-put-body-rank2-axis-threshold",
        "0.01",
        "--trajectory-route-put-body-rank2-translation-threshold",
        "0.06",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase911-put-sparse-body-seed72.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase911_put_sparse_body_revalidation": {
        "task": TASK,
        "seed": 730072,
        "source": "phase788_protocol_safe_sparse_body_router",
        "historical_candidate_successes": 1,
        "historical_trials": 8,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
