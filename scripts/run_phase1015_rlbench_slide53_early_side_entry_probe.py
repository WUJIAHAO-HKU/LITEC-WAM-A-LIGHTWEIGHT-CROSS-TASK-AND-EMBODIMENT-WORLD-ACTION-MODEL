#!/usr/bin/env python3
"""Route-53 probe with side entry before its observed cabinet-top collision."""

from __future__ import annotations

import run_phase1014_rlbench_slide53_rgbd_side_entry_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-pose-gated-side-entry-lead-frames", "36",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1015-slide53-early-side-entry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1015_slide53_early_side_entry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 3, "selected_train_route": 53,
        "side_entry_lead_frames": 36,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
