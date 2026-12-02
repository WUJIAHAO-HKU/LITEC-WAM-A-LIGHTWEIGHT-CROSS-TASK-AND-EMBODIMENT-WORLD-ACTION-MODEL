#!/usr/bin/env python3
"""Route-52 probe using a train-derived collision-safe side entry."""

from __future__ import annotations

import run_phase1009_rlbench_slide52_early_rgbd_align_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1010-slide52-side-entry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1010_slide52_side_entry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "selected_train_route": 52,
        "side_entry": "train-precontact-xy_then_train-grasp-z",
        "side_entry_lead_frames": 21,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
