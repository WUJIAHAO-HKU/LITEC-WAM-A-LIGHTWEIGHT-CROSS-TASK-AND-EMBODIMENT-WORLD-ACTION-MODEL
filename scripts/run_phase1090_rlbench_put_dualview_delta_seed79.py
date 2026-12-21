#!/usr/bin/env python3
"""Screen the Put dual-view sparse dynamics gate on release-stage failure seed 79."""

from __future__ import annotations

import run_phase1089_rlbench_put_dualview_delta_seed73 as base


runner = base.runner
runner.SEEDS = (730079,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1090-put-dualview-seed79.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1090_release_stage_screen": {
        "task": base.TASK,
        "seed": 730079,
        "parent_success": False,
        "parent_reached_authorized_release": True,
        "selection_reason": "failed seed with observable closed carry and release",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.EXPERT.exists():
        raise FileNotFoundError(base.EXPERT)
    runner.main()
