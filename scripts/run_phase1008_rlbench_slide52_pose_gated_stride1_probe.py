#!/usr/bin/env python3
"""Fixed-state route-52 probe with physical cursor and adjacent-pose targets."""

from __future__ import annotations

import run_phase1007_rlbench_slide52_pose_gated_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1008-slide52-pose-gated-stride1.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1008_slide52_pose_gated_stride1": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 0, "selected_train_route": 52,
        "slide_observation_progress_anchor": False,
        "pose_gated_forward_route_indices": [52],
        "pose_gated_target_stride": 1,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
