#!/usr/bin/env python3
"""Closed-loop gate for world-action correction on OpenFridge champion."""

from __future__ import annotations

from pathlib import Path

import run_phase1084_rlbench_open_fridge_fixed_pick_composite_gate as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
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
    "sparseroute-wam.rlbench-phase1133-open-fridge-champion-action-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1133_open_fridge_world_action_gate": {
        "parent_gate_successes": 5,
        "parent_gate_trials": 8,
        "selection_baseline_successes": 2,
        "selection_candidate_successes": 5,
        "selection_new_success_seeds": [730064, 730067, 730070],
        "selection_lost_success_seeds": [],
        "expert_parameter_count": 346143,
        "closed_loop_gate_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not EXPERT.exists():
        raise FileNotFoundError(EXPERT)
    runner.main()
