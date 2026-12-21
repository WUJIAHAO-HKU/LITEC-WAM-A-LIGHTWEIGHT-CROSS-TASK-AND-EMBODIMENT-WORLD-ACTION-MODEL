#!/usr/bin/env python3
"""Paired offline-selection baseline for the accepted ToiletSeatUp branch."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
runner.TASKS = ("toilet_seat_up",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1134-toilet-up-champion-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1134_toilet_up_champion_selection": {
        "parent_gate": "phase913/phase1086",
        "parent_gate_successes": 6,
        "parent_gate_trials": 8,
        "offline_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
