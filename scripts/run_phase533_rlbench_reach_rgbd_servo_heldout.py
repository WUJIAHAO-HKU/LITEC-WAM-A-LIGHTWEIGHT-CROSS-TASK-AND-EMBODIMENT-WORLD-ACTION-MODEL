#!/usr/bin/env python3
"""One-shot held-out development gate for the frozen Phase532 reach policy."""

from __future__ import annotations

import run_phase532_rlbench_reach_rgbd_servo_calibration  # noqa: F401
import run_phase509_rlbench_trainonly_pure_wam_gate as runner


runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase533-reach-rgbd-servo-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": True,
    "frozen_after_calibration": True,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
