#!/usr/bin/env python3
"""Screen train-only RGB-D contact alignment on ToiletSeatDown's failure."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("toilet_seat_down",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge",
        "results/phase1188_rlbench_toilet_down_grasp_ridge/toilet_down_grasp_ridge.npz",
        "--trajectory-route-toilet-grasp-ridge-tasks", "toilet_seat_down",
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.05",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1189-toilet-down-grasp-ridge-screen.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1189_screen": {
    "task": "toilet_seat_down", "seed": 730079,
    "alignment": "train_only_rgbd_contact_ridge",
    "optimization_episode_indices": [0, 63],
    "selection_episode_indices": [64, 71],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
