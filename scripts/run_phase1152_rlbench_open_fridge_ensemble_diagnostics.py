#!/usr/bin/env python3
"""Selection-only uncertainty diagnostics for two OpenFridge action experts."""

from __future__ import annotations

from pathlib import Path

import run_phase1132_rlbench_open_fridge_champion_action_selection as base


runner = base.runner
parent_policy_command = runner.policy_command
SECONDARY = Path(
    "results/phase1125_rlbench_open_fridge_world_action_expert/seed_20260973/"
    "expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-dualview-delta-expert-secondary",
        str(SECONDARY.resolve()),
        "--trajectory-route-open-fridge-dualview-action-max-disagreement",
        "0.1",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1152-open-fridge-ensemble-diagnostics.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1152_action_ensemble_diagnostics": {
        "primary_seed": 20260974,
        "secondary_seed": 20260973,
        "rejection_threshold_m": 0.1,
        "diagnostic_only": True,
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not SECONDARY.exists():
        raise FileNotFoundError(SECONDARY)
    runner.main()
