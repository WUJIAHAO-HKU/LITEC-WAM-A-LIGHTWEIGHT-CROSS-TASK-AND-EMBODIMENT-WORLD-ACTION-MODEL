#!/usr/bin/env python3
"""Select a train-fitted 3-D hinge-arc margin for ToiletSeatUp."""

from __future__ import annotations

import os

import run_phase1134_rlbench_toilet_up_champion_selection as base


EXTENSION = float(os.environ["PHASE1135_EXTENSION"])
if EXTENSION not in {0.005, 0.010, 0.020, 0.030}:
    raise ValueError("unsupported Phase1135 arc extension")

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-seat-arc-extension",
        f"{EXTENSION:.3f}",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1135-toilet-up-arc-selection.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1135_train_fitted_toilet_hinge_arc": {
        "terminal_arc_extension_m": EXTENSION,
        "fit": "3-D PCA plane plus least-squares circle",
        "maximum_train_episode_index": 63,
        "offline_selection_episode_indices": [64, 71],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
