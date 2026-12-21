#!/usr/bin/env python3
"""Held-out development gate for the exact Phase642 overlay."""

from __future__ import annotations

import os

os.environ["PHASE765_VARIANT"] = "overlay"
import run_phase765_rlbench_open_fridge_exact_reproduction as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase766-open-fridge-exact-overlay-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase765_exact_phase642_reproduction": {
        **runner.POLICY_METADATA_EXTRA["phase765_exact_phase642_reproduction"],
        "heldout_development_used": True,
        "heldout_episode_indices": [76, 79],
    },
}


if __name__ == "__main__":
    runner.main()
