#!/usr/bin/env python3
"""Paired fixed-state PutUmbrella test of the train-only world-action head."""

from __future__ import annotations

from pathlib import Path

import run_phase1157_rlbench_put_fixed_selection_baseline as base


runner = base.runner
parent_policy_command = base.runner.policy_command
EXPERT = Path(
    "results/phase1119_rlbench_put_world_action_expert/seed_20260971/"
    "expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-delta-expert",
        str(EXPERT.resolve()),
        "--trajectory-route-put-dualview-action-head",
        "--trajectory-route-put-dualview-action-max-steps",
        "2",
        "--trajectory-route-put-dualview-action-weight",
        "1.0",
        "--trajectory-route-put-dualview-action-max-step",
        "0.012",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1158-put-fixed-selection-world-action.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1158_put_world_action_fixed_selection": {
        "expert_seed": 20260971,
        "expert_parameter_count": 346143,
        "action_pulses": 2,
        "action_weight": 1.0,
        "maximum_action_step_m": 0.012,
        "offline_selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not EXPERT.exists():
        raise FileNotFoundError(EXPERT)
    runner.main()
