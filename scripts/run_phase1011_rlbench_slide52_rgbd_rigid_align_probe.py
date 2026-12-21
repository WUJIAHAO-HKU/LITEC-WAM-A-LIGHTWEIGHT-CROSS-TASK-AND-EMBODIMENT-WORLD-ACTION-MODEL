#!/usr/bin/env python3
"""Route-52 side-entry probe with policy-visible RGB-D rigid alignment."""

from __future__ import annotations

import run_phase1010_rlbench_slide52_side_entry_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-wide-recovery-route-indices", "3", "9", "52",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1011-slide52-rgbd-rigid-align.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1011_slide52_rgbd_rigid_align": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "maximum_policy_visible_alignment_m": 0.13,
        "wide_recovery_route_indices": [3, 9, 52],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
