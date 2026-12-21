#!/usr/bin/env python3
"""Known-success seed65 screen for the learned Plug terminal correction."""

from __future__ import annotations

import run_phase1295_rlbench_plug_terminal_correction_seed66 as base


runner = base.runner
runner.SEEDS = (730065,)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1296-plug-terminal-correction-seed65.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1296_second_known_success_gate": {
        "episode_indices": [65, 65],
        "baseline_phase1262_success": True,
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
