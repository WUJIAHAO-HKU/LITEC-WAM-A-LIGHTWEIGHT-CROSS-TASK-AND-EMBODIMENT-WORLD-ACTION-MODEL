#!/usr/bin/env python3
"""Screen visual-progress stall recovery on both ToiletSeatUp failures."""
from __future__ import annotations

from pathlib import Path
import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("toilet_seat_up",)
runner.SEEDS = (730077, 730079)
checkpoint = Path("results/phase637_rlbench_toilet_up_observation_progress/selected/route_best.pt")
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint", str(checkpoint),
        "--trajectory-route-observation-progress-tasks", "toilet_seat_up",
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        "toilet_seat_up",
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "74",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1199-toilet-up-progress-recovery-screen2.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1199_screen": {
    "task": "toilet_seat_up", "seeds": [730077, 730079],
    "expert": str(checkpoint), "maximum_train_route_candidates": 3,
    "stall_window": 28, "minimum_step": 74,
    "optimization_episode_indices": [0, 63],
    "selection_episode_indices": [64, 71],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
