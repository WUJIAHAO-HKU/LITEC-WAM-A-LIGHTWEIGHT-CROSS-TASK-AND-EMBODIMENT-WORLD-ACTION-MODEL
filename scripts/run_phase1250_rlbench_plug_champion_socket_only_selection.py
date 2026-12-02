#!/usr/bin/env python3
"""Evaluate the champion-parent socket-only Plug endpoint on selection seeds."""

from __future__ import annotations

import run_phase1249_rlbench_plug_champion_seed66_socket_only as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1250-plug-champion-socket-only-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1250_socket_only_selection": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase913 composite via phase1100 rank0",
        "paired_baseline": "results/phase1100_rlbench_plug_selection_routes/rank0",
        "paired_baseline_successes": 1,
        "paired_baseline_trials": 8,
        "only_change": "train-only robust socket-only terminal XYZ expert",
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
