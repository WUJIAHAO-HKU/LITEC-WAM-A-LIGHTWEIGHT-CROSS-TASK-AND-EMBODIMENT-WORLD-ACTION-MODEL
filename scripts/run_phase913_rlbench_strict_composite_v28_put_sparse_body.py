#!/usr/bin/env python3
"""Full MT15 regression with accepted OpenBox and PutUmbrella recoveries."""

from __future__ import annotations

import run_phase908_rlbench_strict_composite_v27_openbox_top5_preserved as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # The PutUmbrella pre-close gate activates contact dwell locally, so the
    # global contact-dwell flag is intentionally omitted to isolate all other tasks.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        "take_umbrella_out_of_umbrella_stand",
        "put_umbrella_in_umbrella_stand",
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
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase913-strict-composite-v28-put-sparse-body.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_put_umbrella_sparse_body_v28": {
        "baseline_successes": 0,
        "candidate_successes": 2,
        "trials": 8,
        "new_success_seeds": [730072, 730074],
        "lost_success_seeds": [],
        "candidate_errors": 0,
        "global_contact_dwells_enabled": False,
        "task_local_preclose_gate_enables_dwell": True,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
