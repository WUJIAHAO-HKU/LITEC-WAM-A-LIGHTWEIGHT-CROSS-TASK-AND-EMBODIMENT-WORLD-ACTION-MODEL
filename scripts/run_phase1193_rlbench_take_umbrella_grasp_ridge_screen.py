#!/usr/bin/env python3
"""Screen the train-only RGB-D contact ridge on TakeUmbrella's lone failure."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("take_umbrella_out_of_umbrella_stand",)
runner.SEEDS = (730077,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge",
        "results/phase1192_rlbench_take_umbrella_grasp_ridge/take_umbrella_grasp_ridge.npz",
        "--trajectory-route-toilet-grasp-ridge-tasks",
        "take_umbrella_out_of_umbrella_stand",
        "--trajectory-route-toilet-grasp-ridge-max-shift", "0.05",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1193-take-umbrella-grasp-ridge-screen.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1193_screen": {
    "task": "take_umbrella_out_of_umbrella_stand", "seed": 730077,
    "alignment": "train_only_rgbd_contact_ridge",
    "optimization_episode_indices": [0, 63],
    "selection_episode_indices": [64, 71],
    "shared_body_frozen": True, "policy_privileged_state_used": False,
    "official_validation_data_used": False, "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
