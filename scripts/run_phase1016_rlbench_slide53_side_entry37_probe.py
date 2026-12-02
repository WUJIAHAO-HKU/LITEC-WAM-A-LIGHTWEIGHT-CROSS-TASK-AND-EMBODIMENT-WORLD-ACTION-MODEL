#!/usr/bin/env python3
"""Route-53 probe entering one frame before the observed collision."""

from __future__ import annotations

import run_phase1015_rlbench_slide53_early_side_entry_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-pose-gated-side-entry-lead-frames", "37",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1016-slide53-side-entry37.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1016_slide53_side_entry37": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 3, "selected_train_route": 53,
        "side_entry_lead_frames": 37,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
