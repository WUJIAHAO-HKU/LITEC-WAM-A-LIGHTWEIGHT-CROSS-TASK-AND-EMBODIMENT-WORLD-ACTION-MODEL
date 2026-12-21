#!/usr/bin/env python3
"""Held-out development gate for Phase638 ToiletSeatUp recovery."""

from __future__ import annotations

import run_phase638_rlbench_toilet_up_progress_recovery_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase639-toilet-up-progress-recovery-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "toilet_up_observation_progress_recovery": {
        **runner.POLICY_METADATA_EXTRA["toilet_up_observation_progress_recovery"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
