#!/usr/bin/env python3
"""Screen a 70 mm visual grasp-alignment cap on the lone ToiletSeatUp gate failure."""

from __future__ import annotations

import run_phase1145_rlbench_toilet_up_fixed_gate_baseline as base


runner = base.runner
runner.SEEDS = (730079,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.07"
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1165-toilet-up-shift70-fail-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1165_shift70_fail_screen": {
        "fixed_state_episode_index": 79,
        "toilet_grasp_ridge_max_shift_m": 0.07,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
