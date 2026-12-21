#!/usr/bin/env python3
"""Paired selection of world-action correction on the OpenFridge champion."""

from __future__ import annotations

from pathlib import Path

import run_phase1131_rlbench_open_fridge_champion_selection as base


runner = base.runner
parent_policy_command = runner.policy_command
EXPERT = Path(
    "results/phase1125_rlbench_open_fridge_world_action_expert/seed_20260974/"
    "expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-dualview-delta-expert",
        str(EXPERT.resolve()),
        "--trajectory-route-open-fridge-dualview-action-head",
        "--trajectory-route-open-fridge-dualview-action-stall-steps",
        "8",
        "--trajectory-route-open-fridge-dualview-action-max-steps",
        "16",
        "--trajectory-route-open-fridge-dualview-action-weight",
        "0.35",
        "--trajectory-route-open-fridge-dualview-action-max-step",
        "0.012",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1132-open-fridge-champion-action-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1132_world_action_on_champion": {
        "parent_gate": "phase1084/phase981",
        "expert_seed": 20260974,
        "expert_parameter_count": 346143,
        "offline_selection_episode_indices": [64, 71],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not EXPERT.exists():
        raise FileNotFoundError(EXPERT)
    runner.main()
