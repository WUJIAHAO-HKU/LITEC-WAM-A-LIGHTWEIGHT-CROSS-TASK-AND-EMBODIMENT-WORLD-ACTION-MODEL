#!/usr/bin/env python3
"""Focused seed66 retention probe with a 10 cm RGB-D correction cap."""

from __future__ import annotations

import run_phase968_rlbench_open_fridge_full_ridge_seed73 as probe


probe.runner.SEEDS = (730066,)
probe.STATE_BANK = (
    probe.runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"
)
probe.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase969-open-fridge-full-ridge-seed66.v1"
)
probe.runner.POLICY_METADATA_EXTRA = {
    **probe.runner.POLICY_METADATA_EXTRA,
    "phase969_open_fridge_full_ridge_seed66": {
        "state_bank": str(probe.STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "maximum_xy_shift_m": 0.10,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    probe.runner.main()
