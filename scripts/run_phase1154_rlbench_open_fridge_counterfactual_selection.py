#!/usr/bin/env python3
"""Selection test for conservative counterfactual OpenFridge action gating."""

from __future__ import annotations

import run_phase1132_rlbench_open_fridge_champion_action_selection as base


runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-counterfactual-gate",
        "--trajectory-route-open-fridge-counterfactual-min-gain",
        "-0.001",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1154-open-fridge-counterfactual-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1154_counterfactual_selection": {
        "minimum_future_latent_mae_gain": -0.001,
        "threshold_source": "selection-only phase1153 diagnostics",
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
