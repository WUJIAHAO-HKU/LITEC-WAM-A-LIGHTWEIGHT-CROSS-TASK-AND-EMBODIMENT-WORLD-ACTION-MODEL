#!/usr/bin/env python3
"""Screen the train-only dual-view sparse dynamics release gate on failed seed 73."""

from __future__ import annotations

from pathlib import Path

import run_phase918_rlbench_put_endpoint_rank0_paired8 as base


TASK = "put_umbrella_in_umbrella_stand"
EXPERT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase1088_rlbench_put_dualview_delta_expert/seed_20260929/expert_best.pt"
)
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-delta-expert",
        str(EXPERT),
        "--trajectory-route-put-dualview-release-threshold",
        "0.50",
        "--trajectory-route-put-dualview-max-block-steps",
        "3",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1089-put-dualview-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1089_put_dualview_sparse_dynamics_screen": {
        "task": TASK,
        "seed": 730073,
        "parent_success": False,
        "expert": str(EXPERT),
        "expert_parameter_count": 345688,
        "future_target": "frozen-encoder front+wrist latent delta at t+16",
        "activation": "put_task_and_closed_gripper_and_guarded_open_request",
        "maximum_block_steps": 3,
        "maximum_train_episode_index": 63,
        "selection_episode_indices": list(range(64, 72)),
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
