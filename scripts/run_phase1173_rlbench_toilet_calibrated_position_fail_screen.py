#!/usr/bin/env python3
"""Ablate quaternion adaptation while retaining selection-calibrated position."""

from __future__ import annotations

import run_phase1145_rlbench_toilet_up_fixed_gate_baseline as base


runner = base.runner
runner.SEEDS = (730079,)
RIDGE = runner.ROOT / "results/phase1173_rlbench_toilet_calibrated_position_ridge/toilet_calibrated_position_ridge.npz"
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge", str(RIDGE),
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.035",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1173-toilet-calibrated-position-fail-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1173_calibrated_position_fail_screen": {
        "artifact": str(RIDGE),
        "fixed_state_episode_index": 79,
        "position_cap_m": 0.035,
        "position_bias_source": "offline_selection_episodes_64_71",
        "orientation_residual_enabled": False,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
