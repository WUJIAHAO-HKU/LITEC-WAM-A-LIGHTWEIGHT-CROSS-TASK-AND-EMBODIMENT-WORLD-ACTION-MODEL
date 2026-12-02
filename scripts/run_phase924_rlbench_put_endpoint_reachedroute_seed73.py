#!/usr/bin/env python3
"""Screen reached-waypoint-gated translated Put endpoint approach."""

from __future__ import annotations

import run_phase923_rlbench_put_endpoint_highroute_seed73 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase924-put-reachedroute-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase924_reached_waypoint_gated_side_approach": {
        "task": base.base.base.TASK,
        "seed": 730073,
        "baseline_success": False,
        "pregrasp_reference_steps": 29,
        "position_gate_m": 0.012,
        "orientation_gate_rad": 0.15,
        "local_approach_transform": "full_observed_endpoint_translation",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
