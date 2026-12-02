#!/usr/bin/env python3
"""Seed74 probe: global RGB-D translation followed by local wrist pose alignment."""

from __future__ import annotations

import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730074,)
STATE_BANK = runner.ROOT / "results/phase784_rlbench_open_fridge_state_bank"
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.20",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm", "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override", "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance", "0.0",
        "--trajectory-route-open-fridge-alignment",
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance", "0.0",
        "--trajectory-route-open-fridge-max-shift", "0.15",
        "--trajectory-route-max-candidates", "1",
        "--trajectory-route-alternate-max-candidates", "1",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase966-open-fridge-ridge20cm-local-alignment-seed74.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase966_open_fridge_ridge20cm_local_alignment_seed74": {
        "state_bank": str(STATE_BANK),
        "artifact": str(RIDGE),
        "development_episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "maximum_global_xy_shift_m": 0.20,
        "maximum_local_xy_shift_m": 0.15,
        "global_rgbd_translation": True,
        "local_wrist_rgbd_pose_alignment": True,
        "maximum_route_candidates": 1,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
