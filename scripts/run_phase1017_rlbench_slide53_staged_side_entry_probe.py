#!/usr/bin/env python3
"""Route-53 probe with separated descent, wrist rotation, and lateral entry."""

from __future__ import annotations

import run_phase1016_rlbench_slide53_side_entry37_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1017-slide53-staged-side-entry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1017_slide53_staged_side_entry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "retrieval_rank": 3, "selected_train_route": 53,
        "side_entry_stages": ["vertical_descent", "in_place_rotation", "lateral_grasp"],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
