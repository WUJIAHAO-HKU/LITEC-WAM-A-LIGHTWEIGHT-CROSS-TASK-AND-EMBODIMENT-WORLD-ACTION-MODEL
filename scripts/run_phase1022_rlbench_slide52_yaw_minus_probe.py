#!/usr/bin/env python3
"""Route-52 dual-consistency probe with -0.35 rad local wrist yaw."""

from __future__ import annotations

import run_phase1020_rlbench_slide52_dual_consistency_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-pose-gated-yaw-offset-rad", "-0.35",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1022-slide52-yaw-minus.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1022_slide52_yaw_minus": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52, "local_wrist_yaw_offset_rad": -0.35,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
