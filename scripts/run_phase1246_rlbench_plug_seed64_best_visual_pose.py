#!/usr/bin/env python3
"""Test best-observed terminal pose retention on Plug selection seed 64.

The policy uses only live RGB-D measurements.  Relative to phase1245, the
shared weights, route, 30 mm cap, action horizon, and release offset are held
fixed; only the release pose is selected from the minimum observed terminal
visual residual rather than the final noisy measurement.
"""

from __future__ import annotations

import run_phase1245_rlbench_plug_seed64_visual_cap30mm as base


runner = base.runner
runner.SEEDS = (730064,)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1246-plug-seed64-best-visual-pose.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1246_best_observed_visual_pose": {
        "episode_indices": [64, 64],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase1245_visual_cap30mm_diagnostic",
        "only_change": (
            "release from the lowest live RGB-D residual pose observed within "
            "the fixed 12-step terminal window"
        ),
        "selection_signal": "policy-visible wrist RGB-D residual only",
        "maximum_step_m": 0.012,
        "maximum_total_offset_m": 0.03,
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
