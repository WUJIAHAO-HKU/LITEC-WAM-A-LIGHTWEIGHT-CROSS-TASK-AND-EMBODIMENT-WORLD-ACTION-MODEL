#!/usr/bin/env python3
"""Fourth-ranked route-53 probe with RGB-D-aligned side entry."""

from __future__ import annotations

import run_phase1012_rlbench_slide52_closed_pull_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-rank", "3",
        "--trajectory-route-observation-progress-forward-only-route-indices", "20", "53",
        "--trajectory-route-slide-pose-gated-forward-route-indices", "53",
        "--trajectory-route-slide-wide-recovery-route-indices", "3", "9", "53",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1014-slide53-rgbd-side-entry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1014_slide53_rgbd_side_entry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 3, "selected_train_route": 53,
        "pregrasp_progress": "physical-pose-gated-side-entry",
        "postgrasp_progress": "monotonic-single-frame",
        "maximum_policy_visible_alignment_m": 0.13,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
