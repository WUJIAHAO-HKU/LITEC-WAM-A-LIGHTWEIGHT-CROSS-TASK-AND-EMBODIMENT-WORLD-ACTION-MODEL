#!/usr/bin/env python3
"""Verify the two accepted contact routes coexist with ToiletSeatUp in one policy."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = (
    "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand",
    "toilet_seat_up",
)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge-task-checkpoint",
        "toilet_seat_down=results/phase1188_rlbench_toilet_down_grasp_ridge/toilet_down_grasp_ridge.npz",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1200-composed-contact-routes-gate24.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1200_gate": {
    "tasks": list(runner.TASKS), "gate_episode_indices": [72, 79],
    "composition": {
        "toilet_seat_down": "task_specific_train_only_rgbd_ridge",
        "take_umbrella_out_of_umbrella_stand": "strict_then_low_resolution_rgbd_fallback",
        "toilet_seat_up": "unchanged_parent_train_only_rgbd_ridge",
    },
    "acceptance": "down 8/8; take 8/8; up no regression below 6/8",
    "optimization_episode_indices": [0, 63],
    "selection_episode_indices": [64, 71],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
