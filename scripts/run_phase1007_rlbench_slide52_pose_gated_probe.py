#!/usr/bin/env python3
"""Fixed-state route-52 probe driven only by physical pose progress."""

from __future__ import annotations

import run_phase1005_rlbench_slide52_forward_probe as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-anchor-tasks",
        "open_fridge",
        "--trajectory-route-slide-pose-gated-forward-route-indices",
        "52",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1007-slide52-pose-gated.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1007_slide52_pose_gated": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 0, "selected_train_route": 52,
        "slide_observation_progress_anchor": False,
        "pose_gated_forward_route_indices": [52],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
