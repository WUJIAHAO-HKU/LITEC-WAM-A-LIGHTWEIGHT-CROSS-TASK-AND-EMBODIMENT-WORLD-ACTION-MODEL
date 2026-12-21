#!/usr/bin/env python3
"""Selection-only counterfactual latent-gain diagnostics for OpenFridge."""

from __future__ import annotations

import run_phase1132_rlbench_open_fridge_champion_action_selection as base


runner = base.runner
runner.SEEDS = (730064, 730067, 730068, 730069, 730070, 730071)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-counterfactual-gate",
        "--trajectory-route-open-fridge-counterfactual-min-gain",
        "-1.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1153-open-fridge-counterfactual-diagnostics.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1153_counterfactual_latent_diagnostics": {
        "score": "baseline_future_latent_mae_minus_candidate_future_latent_mae",
        "reference": "selected train-only route future latent",
        "diagnostic_minimum_gain": -1.0,
        "offline_selection_episode_indices": [64, 67, 68, 69, 70, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
