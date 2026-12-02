#!/usr/bin/env python3
"""Held-out development replay for the Phase775-selected OpenFridge head."""

from __future__ import annotations

import run_phase775_rlbench_open_fridge_object_frame_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase776-open-fridge-object-frame-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase776_open_fridge_object_frame_heldout": {
        "variant": base.VARIANT,
        "heldout_development_episode_indices": [76, 79],
        "selection_rule": "combined eight-seed gain >=2 with zero baseline-success loss",
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
