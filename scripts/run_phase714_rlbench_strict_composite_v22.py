#!/usr/bin/env python3
"""Full MT15 replay with accepted CloseFridge and ToiletSeatUp isolated heads."""

from __future__ import annotations

import run_phase681_rlbench_strict_composite_v21 as base


runner = base.runner
parent_policy_command = base.policy_command
RIDGE = (
    runner.ROOT
    / "results/phase711_rlbench_toilet_grasp_ridge/toilet_grasp_ridge.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge", str(RIDGE),
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.05",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase714-strict-composite-v22.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_toilet_grasp_ridge": {
        "artifact": str(RIDGE),
        "calibration_successes": 4,
        "calibration_trials": 4,
        "heldout_successes": 3,
        "heldout_trials": 4,
        "maximum_xy_shift_m": 0.05,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
