#!/usr/bin/env python3
"""Heldout gate for accepted CloseMicrowave route-7 rank-2 fallback."""

from __future__ import annotations

import run_phase719_rlbench_close_microwave_route7_rank2_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase720-close-microwave-route7-rank2-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_route7_rank2_calibration": {
        **runner.POLICY_METADATA_EXTRA["close_microwave_route7_rank2_calibration"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
