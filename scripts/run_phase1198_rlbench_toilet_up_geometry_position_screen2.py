#!/usr/bin/env python3
"""Screen the selection-better geometry ridge on both ToiletSeatUp failures."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("toilet_seat_up",)
runner.SEEDS = (730077, 730079)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge",
        "results/phase1198_rlbench_toilet_up_geometry_position/toilet_geometry_position.npz",
        "--trajectory-route-toilet-grasp-ridge-tasks", "toilet_seat_up",
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.05",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1198-toilet-up-geometry-position-screen2.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1198_screen": {
    "task": "toilet_seat_up", "seeds": [730077, 730079],
    "adapter": "selection_better_sparse_geometry_position_only",
    "optimization_episode_indices": [0, 63],
    "selection_episode_indices": [64, 71],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
