#!/usr/bin/env python3
"""One-shot held-out gate for frozen Phase538 close_microwave rank two."""

from __future__ import annotations

import os

os.environ["PHASE538_ROUTE_RANK"] = "2"

import run_phase538_rlbench_close_microwave_route_rank_calibration  # noqa: E402,F401
import run_phase509_rlbench_trainonly_pure_wam_gate as runner  # noqa: E402


runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase539-close-microwave-rank2-heldout.v1"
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
