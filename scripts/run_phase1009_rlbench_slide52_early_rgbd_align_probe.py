#!/usr/bin/env python3
"""Route-52 physical-cursor probe with earlier policy-visible RGB-D alignment."""

from __future__ import annotations

import run_phase1008_rlbench_slide52_pose_gated_stride1_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1009-slide52-early-rgbd-align.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1009_slide52_early_rgbd_align": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 0, "selected_train_route": 52,
        "pose_gated_target_stride": 1,
        "rgbd_alignment_lead_frames": 24,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
