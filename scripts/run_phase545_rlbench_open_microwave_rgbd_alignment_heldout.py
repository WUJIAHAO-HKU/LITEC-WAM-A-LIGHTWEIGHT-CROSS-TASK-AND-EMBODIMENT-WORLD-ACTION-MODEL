#!/usr/bin/env python3
"""Held-out development confirmation for Phase543 open-microwave alignment."""

from __future__ import annotations

import run_phase543_rlbench_open_microwave_rgbd_alignment_calibration as calibration


runner = calibration.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase545-open-microwave-rgbd-alignment-heldout.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": True,
}


if __name__ == "__main__":
    runner.main()
